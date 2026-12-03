"""Privacy-preserving audit and leakage-safe splits for IndicVoices Parquet shards."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, cast

from switchsure_ml.dataset_manifest import (
    DataRecord,
    DatasetManifest,
    DatasetSource,
    DataSplit,
    EvidenceStatus,
)

from .normalization import NORMALIZATION_VERSION

_SESSION_PATH: Final = re.compile(r"^(?P<session>.+)_chunk_(?P<chunk>[1-9][0-9]*)\.flac$")
_REQUIRED_COLUMNS: Final = frozenset(
    {"audio_filepath", "duration", "lang", "scenario", "speaker_id"}
)
_SPLIT_ORDER: Final = (
    DataSplit.TRAIN,
    DataSplit.CALIBRATION,
    DataSplit.VALIDATION,
    DataSplit.TEST,
)
_BRACKET_ANNOTATION: Final = re.compile(r"\[([^\[\]]+)\]")
# Exact ontology in AI4Bharat/IndicVoices data_prep_scripts/utils_dataset_clean.py.
# Matching is deliberately case-sensitive because the upstream transformation is.
_OFFICIAL_NOISE_TAGS: Final = frozenset(
    {
        "TV",
        "animal",
        "baby",
        "baby_crying",
        "baby_talking",
        "barking",
        "beep",
        "bell",
        "bird_squawk",
        "breathing",
        "buzz",
        "buzzer",
        "child",
        "child_crying",
        "child_laughing",
        "child_talking",
        "child_whining",
        "child_yelling",
        "children",
        "children_talking",
        "children_yelling",
        "chiming",
        "clanging",
        "clanking",
        "click",
        "clicking",
        "clink",
        "clinking",
        "cough",
        "dishes",
        "door",
        "footsteps",
        "gasp",
        "groan",
        "hiss",
        "hmm",
        "horn",
        "hum",
        "inhaling",
        "laughter",
        "meow",
        "motorcycle",
        "music",
        "noise",
        "nose_blowing",
        "Persistent-noise-end",
        "Persistent-noise-start",
        "phone_ringing",
        "phone_vibrating",
        "popping",
        "pounding",
        "printer",
        "rattling",
        "ringing",
        "rustling",
        "scratching",
        "screeching",
        "sigh",
        "singing",
        "siren",
        "smack",
        "sneezing",
        "sniffing",
        "Sniffle",
        "snorting",
        "squawking",
        "squeak",
        "stammers",
        "static",
        "swallowing",
        "talking",
        "tapping",
        "throat_clearing",
        "thumping",
        "tone",
        "tones",
        "trill",
        "tsk",
        "typewriter",
        "ugh",
        "uhh",
        "uh-huh",
        "umm",
        "unintelligible",
        "wheezing",
        "whispering",
        "whistling",
        "yawning",
        "yelling",
    }
)
_DATASET_ID: Final = "ai4bharat-indicvoices-tamil"


class IndicVoicesAuditError(ValueError):
    """Raised when an input cannot produce a defensible split artifact."""


@dataclass(frozen=True, slots=True)
class SplitRatios:
    """Four-way experiment split ratios."""

    train: float = 0.7
    calibration: float = 0.1
    validation: float = 0.1
    test: float = 0.1

    def __post_init__(self) -> None:
        values = self.as_mapping()
        if any(not math.isfinite(value) or value <= 0 for value in values.values()):
            raise ValueError("all split ratios must be finite and greater than zero")
        if not math.isclose(sum(values.values()), 1.0, abs_tol=1e-9):
            raise ValueError("split ratios must sum to 1.0")

    def as_mapping(self) -> dict[DataSplit, float]:
        return {
            DataSplit.TRAIN: self.train,
            DataSplit.CALIBRATION: self.calibration,
            DataSplit.VALIDATION: self.validation,
            DataSplit.TEST: self.test,
        }


@dataclass(frozen=True, slots=True)
class _PrivateRecord:
    shard_name: str
    shard_sha256: str
    row_index: int
    audio_path: str
    audio_sha256: str
    speaker_id: str
    session_id: str
    duration_ms: int
    language: str
    scenario: str
    transcript: str | None
    english_annotations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Component:
    speakers: tuple[str, ...]
    sessions: tuple[str, ...]
    record_indexes: tuple[int, ...]
    duration_ms: int


class _DisjointSet:
    def __init__(self) -> None:
        self._parents: dict[str, str] = {}

    def find(self, value: str) -> str:
        self._parents.setdefault(value, value)
        parent = self._parents[value]
        if parent != value:
            self._parents[value] = self.find(parent)
        return self._parents[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self._parents[max(left_root, right_root)] = min(left_root, right_root)


def derive_session_id(audio_path: str) -> str:
    """Return the path base before ``_chunk_N.flac`` or fail closed."""

    if not audio_path or "\\" in audio_path:
        raise IndicVoicesAuditError("audio path must be a non-empty POSIX path")
    path = PurePosixPath(audio_path)
    if path.is_absolute() or ".." in path.parts or str(path) != audio_path:
        raise IndicVoicesAuditError("audio path must be normalized, relative, and traversal-free")
    match = _SESSION_PATH.fullmatch(audio_path)
    if match is None:
        raise IndicVoicesAuditError(
            "audio path does not match <session>_chunk_<positive integer>.flac"
        )
    return match.group("session")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _key(salt: str, namespace: str, value: str) -> str:
    return hashlib.sha256(f"{salt}:{namespace}:{value}".encode()).hexdigest()


def _stable_hash(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def lexical_english_annotations(value: str) -> tuple[str, ...]:
    """Return non-noise bracket annotations under the official IndicVoices ontology."""

    if not isinstance(value, str):
        raise IndicVoicesAuditError("unsanitized_normalized is null or not text")
    return tuple(
        match.group(1).strip()
        for match in _BRACKET_ANNOTATION.finditer(value)
        if match.group(1) not in _OFFICIAL_NOISE_TAGS and match.group(1).strip()
    )


def _read_records(
    shards: Sequence[Path],
    *,
    lexical_english_only: bool = False,
    include_references: bool = False,
) -> tuple[list[_PrivateRecord], list[dict[str, object]]]:
    try:
        import pyarrow as pa  # type: ignore[import-untyped]
        import pyarrow.parquet as pq  # type: ignore[import-untyped]
    except ImportError as error:  # pragma: no cover - packaging contract guards this path
        raise IndicVoicesAuditError("pyarrow is required to audit IndicVoices Parquet") from error

    records: list[_PrivateRecord] = []
    shard_evidence: list[dict[str, object]] = []
    seen_paths: set[str] = set()
    for shard in shards:
        if not shard.is_file():
            raise IndicVoicesAuditError(f"Parquet shard does not exist: {shard}")
        shard_digest = _sha256_file(shard)
        try:
            parquet = pq.ParquetFile(shard)
        except (OSError, pa.ArrowException) as error:
            raise IndicVoicesAuditError(f"cannot read Parquet shard {shard.name}") from error
        columns = set(parquet.schema_arrow.names)
        required = set(_REQUIRED_COLUMNS)
        if lexical_english_only or include_references:
            required.add("unsanitized_normalized")
        if include_references:
            required.add("text")
        missing = sorted(required - columns)
        if missing:
            raise IndicVoicesAuditError(
                f"Parquet shard {shard.name} is missing required columns: {', '.join(missing)}"
            )
        audio_type = parquet.schema_arrow.field("audio_filepath").type
        if not pa.types.is_struct(audio_type) or not {"bytes", "path"} <= {
            field.name for field in audio_type
        }:
            raise IndicVoicesAuditError(
                f"Parquet shard {shard.name} audio_filepath must contain bytes and path"
            )

        initial_count = len(records)
        row_index = 0
        try:
            selected_columns = [
                "audio_filepath",
                "duration",
                "lang",
                "scenario",
                "speaker_id",
            ]
            if lexical_english_only or include_references:
                selected_columns.append("unsanitized_normalized")
            if include_references:
                selected_columns.append("text")
            batches = parquet.iter_batches(
                batch_size=128,
                columns=selected_columns,
            )
            for batch in batches:
                audio = batch.column(0)
                paths = audio.field("path")
                audio_bytes = audio.field("bytes")
                for offset in range(batch.num_rows):
                    source_row_index = row_index
                    row_index += 1
                    path = paths[offset].as_py()
                    payload = audio_bytes[offset].as_py()
                    duration = batch.column(1)[offset].as_py()
                    language = batch.column(2)[offset].as_py()
                    scenario = batch.column(3)[offset].as_py()
                    speaker = batch.column(4)[offset].as_py()
                    annotations: tuple[str, ...] = ()
                    if lexical_english_only or include_references:
                        annotations = lexical_english_annotations(batch.column(5)[offset].as_py())
                    if lexical_english_only and not annotations:
                        continue
                    transcript: str | None = None
                    if include_references:
                        transcript = batch.column(6)[offset].as_py()
                        if not isinstance(transcript, str) or not transcript.strip():
                            raise IndicVoicesAuditError("text transcript is null or empty")
                    if not isinstance(path, str):
                        raise IndicVoicesAuditError("audio path is null or not text")
                    session = derive_session_id(path)
                    if path in seen_paths:
                        raise IndicVoicesAuditError(
                            "duplicate audio path found across input shards"
                        )
                    seen_paths.add(path)
                    if not isinstance(payload, bytes) or not payload:
                        raise IndicVoicesAuditError("audio bytes are null or empty")
                    if not isinstance(speaker, str) or not speaker.strip():
                        raise IndicVoicesAuditError("speaker_id is null or empty")
                    if speaker != speaker.strip():
                        raise IndicVoicesAuditError("speaker_id has surrounding whitespace")
                    if not isinstance(duration, (int, float)) or not math.isfinite(duration):
                        raise IndicVoicesAuditError("duration is null or non-finite")
                    duration_ms = round(float(duration) * 1000)
                    if duration_ms <= 0:
                        raise IndicVoicesAuditError("duration must be greater than zero")
                    if not isinstance(language, str) or not language.strip():
                        raise IndicVoicesAuditError("lang is null or empty")
                    if not isinstance(scenario, str) or not scenario.strip():
                        raise IndicVoicesAuditError("scenario is null or empty")
                    records.append(
                        _PrivateRecord(
                            shard.name,
                            shard_digest,
                            source_row_index,
                            path,
                            hashlib.sha256(payload).hexdigest(),
                            speaker,
                            session,
                            duration_ms,
                            language,
                            scenario,
                            transcript,
                            annotations,
                        )
                    )
        except IndicVoicesAuditError:
            raise
        except (OSError, pa.ArrowException) as error:
            raise IndicVoicesAuditError(f"failed while reading shard {shard.name}") from error
        shard_evidence.append(
            {
                "byte_size": shard.stat().st_size,
                "row_count": len(records) - initial_count,
                "source_row_count": parquet.metadata.num_rows,
                "sha256": shard_digest,
                "shard_name": shard.name,
            }
        )
    if not records:
        raise IndicVoicesAuditError("input shards contain no records")
    return records, shard_evidence


def _components(records: Sequence[_PrivateRecord]) -> list[_Component]:
    disjoint = _DisjointSet()
    for record in records:
        disjoint.union(f"speaker:{record.speaker_id}", f"session:{record.session_id}")
    grouped_indexes: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped_indexes[disjoint.find(f"speaker:{record.speaker_id}")].append(index)
    components: list[_Component] = []
    for indexes in grouped_indexes.values():
        components.append(
            _Component(
                speakers=tuple(sorted({records[index].speaker_id for index in indexes})),
                sessions=tuple(sorted({records[index].session_id for index in indexes})),
                record_indexes=tuple(indexes),
                duration_ms=sum(records[index].duration_ms for index in indexes),
            )
        )
    return components


def _assignment_score(
    split: DataSplit,
    *,
    current: Mapping[DataSplit, int],
    targets: Mapping[DataSplit, float],
    component: _Component,
    seed: int,
) -> tuple[float, str]:
    projected = dict(current)
    projected[split] += component.duration_ms
    loss = sum(((projected[item] - targets[item]) / targets[item]) ** 2 for item in _SPLIT_ORDER)
    return loss, _stable_hash([seed, component.speakers, split.value])


def _assign_components(
    components: Sequence[_Component], ratios: SplitRatios, seed: int
) -> dict[int, DataSplit]:
    if len(components) < len(_SPLIT_ORDER):
        raise IndicVoicesAuditError(
            "at least four disconnected speaker/session components are required for four splits"
        )
    ratio_map = ratios.as_mapping()
    total_duration = sum(component.duration_ms for component in components)
    targets = {split: total_duration * ratio_map[split] for split in _SPLIT_ORDER}
    current = dict.fromkeys(_SPLIT_ORDER, 0)
    counts = dict.fromkeys(_SPLIT_ORDER, 0)
    ordered = sorted(
        enumerate(components),
        key=lambda item: (
            -item[1].duration_ms,
            _stable_hash([seed, item[1].speakers, item[1].sessions]),
        ),
    )
    assigned: dict[int, DataSplit] = {}
    for position, (component_index, component) in enumerate(ordered):
        remaining_after = len(ordered) - position - 1
        empty = [split for split in _SPLIT_ORDER if counts[split] == 0]
        candidates: Iterable[DataSplit] = _SPLIT_ORDER
        if len(empty) > remaining_after:
            candidates = empty

        scored_candidates = [
            (
                _assignment_score(
                    candidate,
                    current=current,
                    targets=targets,
                    component=component,
                    seed=seed,
                ),
                candidate,
            )
            for candidate in candidates
        ]
        selected = min(scored_candidates)[1]
        assigned[component_index] = selected
        current[selected] += component.duration_ms
        counts[selected] += 1
    if any(counts[split] == 0 for split in _SPLIT_ORDER):  # defensive invariant
        raise IndicVoicesAuditError("split assignment produced an empty partition")
    return assigned


def build_indicvoices_artifact(
    shards: Sequence[Path],
    *,
    dataset_revision: str,
    ratios: SplitRatios = SplitRatios(),
    seed: int = 20261123,
    lexical_english_only: bool = False,
) -> dict[str, object]:
    """Audit pinned shards and return a content-addressed, privacy-safe split artifact."""

    if not shards:
        raise IndicVoicesAuditError("at least one Parquet shard is required")
    if not dataset_revision or dataset_revision != dataset_revision.strip():
        raise IndicVoicesAuditError("dataset_revision must be non-empty with no outer whitespace")
    resolved = tuple(sorted((path.resolve() for path in shards), key=lambda item: item.name))
    if len({path.name for path in resolved}) != len(resolved):
        raise IndicVoicesAuditError("input shard basenames must be unique")
    records, shard_evidence = _read_records(resolved, lexical_english_only=lexical_english_only)
    components = _components(records)
    assignments = _assign_components(components, ratios, seed)
    record_splits: dict[int, DataSplit] = {}
    for component_index, component in enumerate(components):
        for record_index in component.record_indexes:
            record_splits[record_index] = assignments[component_index]

    salt = _stable_hash(
        {
            "dataset_revision": dataset_revision,
            "shards": [item["sha256"] for item in shard_evidence],
        }
    )
    public_records: list[dict[str, object]] = []
    for index, record in enumerate(records):
        public_records.append(
            {
                "audio_sha256": record.audio_sha256,
                "duration_ms": record.duration_ms,
                "language": record.language,
                "record_key": _key(salt, "record", record.audio_path),
                "scenario": record.scenario,
                "session_key": _key(salt, "session", record.session_id),
                "source_row_index": record.row_index,
                "source_shard_sha256": record.shard_sha256,
                "speaker_key": _key(salt, "speaker", record.speaker_id),
                "split": record_splits[index].value,
            }
        )
    public_records.sort(key=lambda item: str(item["record_key"]))

    partition_summaries: dict[str, object] = {}
    for split in _SPLIT_ORDER:
        selected = [record for record in public_records if record["split"] == split.value]
        partition_summaries[split.value] = {
            "duration_ms": sum(cast(int, record["duration_ms"]) for record in selected),
            "record_count": len(selected),
            "session_count": len({record["session_key"] for record in selected}),
            "speaker_count": len({record["speaker_key"] for record in selected}),
        }

    artifact: dict[str, object] = {
        "audit": {
            "component_count": len(components),
            "duration_ms": sum(record.duration_ms for record in records),
            "language_counts": dict(sorted(Counter(r.language for r in records).items())),
            "record_count": len(records),
            "scenario_counts": dict(sorted(Counter(r.scenario for r in records).items())),
            "session_count": len({record.session_id for record in records}),
            "speaker_count": len({record.speaker_id for record in records}),
            "status": "passed",
        },
        "dataset": {
            "id": _DATASET_ID,
            "revision": dataset_revision,
            "subset": "tamil",
        },
        "generator": "switchsure_eval.indicvoices",
        "partitions": partition_summaries,
        "privacy": {
            "contains_audio_bytes": False,
            "contains_audio_paths": False,
            "contains_raw_speaker_or_session_ids": False,
            "contains_transcripts": False,
            "identifier_scheme": "salted-sha256",
        },
        "records": public_records,
        "schema_version": "1.0.0",
        "shards": shard_evidence,
        "split_policy": {
            "grouping": "connected-components(speaker_id,derived_session_id)",
            "ratios": {split.value: value for split, value in ratios.as_mapping().items()},
            "seed": seed,
            "session_derivation": "audio_filepath.path base before _chunk_N.flac",
        },
    }
    artifact["selection"] = {
        "lexical_english_only": lexical_english_only,
        "noise_tag_ontology_sha256": _stable_hash(sorted(_OFFICIAL_NOISE_TAGS)),
        "noise_tag_ontology_source": (
            "https://github.com/AI4Bharat/IndicVoices/blob/master/"
            "data_prep_scripts/utils_dataset_clean.py"
        ),
        "rule": (
            "unsanitized_normalized contains at least one bracket annotation not in the "
            "case-sensitive noise_tags ontology from utils_dataset_clean.py"
            if lexical_english_only
            else "all rows"
        ),
    }
    artifact["artifact_sha256"] = _stable_hash(artifact)
    return artifact


def _manifest_payload(manifest: DatasetManifest) -> dict[str, object]:
    source = manifest.sources[0]
    return {
        "manifest_id": manifest.manifest_id,
        "normalization_version": manifest.normalization_version,
        "records": [
            {
                "audio_path": record.audio_path,
                "audio_sha256": record.audio_sha256,
                "dataset_id": record.dataset_id,
                "duration_ms": record.duration_ms,
                "languages": list(record.languages),
                "metadata": dict(record.metadata),
                "record_id": record.record_id,
                "session_id": record.session_id,
                "speaker_id": record.speaker_id,
                "split": record.split.value,
                "transcript_path": record.transcript_path,
            }
            for record in sorted(manifest.records, key=lambda item: item.record_id)
        ],
        "schema_version": manifest.schema_version,
        "sources": [
            {
                "consent_statement": source.consent_statement,
                "consent_status": source.consent_status.value,
                "dataset_id": source.dataset_id,
                "license_expression": source.license_expression,
                "license_status": source.license_status.value,
                "provenance": source.provenance,
                "source_uri": source.source_uri,
                "title": source.title,
                "version": source.version,
            }
        ],
    }


def materialize_indicvoices_dataset(
    shards: Sequence[Path],
    *,
    dataset_revision: str,
    output_root: Path,
    ratios: SplitRatios = SplitRatios(),
    seed: int = 20261123,
    lexical_english_only: bool = False,
) -> tuple[dict[str, object], dict[str, object]]:
    """Materialize private audio/reference files and return audit plus public manifest."""

    if not dataset_revision or dataset_revision != dataset_revision.strip():
        raise IndicVoicesAuditError("dataset_revision must be non-empty with no outer whitespace")
    resolved = tuple(sorted((path.resolve() for path in shards), key=lambda item: item.name))
    if not resolved:
        raise IndicVoicesAuditError("at least one Parquet shard is required")
    if len({path.name for path in resolved}) != len(resolved):
        raise IndicVoicesAuditError("input shard basenames must be unique")
    records, _ = _read_records(
        resolved,
        lexical_english_only=lexical_english_only,
        include_references=True,
    )
    artifact = build_indicvoices_artifact(
        resolved,
        dataset_revision=dataset_revision,
        ratios=ratios,
        seed=seed,
        lexical_english_only=lexical_english_only,
    )
    public_records = cast(list[dict[str, object]], artifact["records"])
    public_by_source = {
        (str(item["source_shard_sha256"]), int(cast(int, item["source_row_index"]))): item
        for item in public_records
    }
    private_by_source = {(record.shard_sha256, record.row_index): record for record in records}
    output_root = output_root.resolve()
    import pyarrow.parquet as pq

    written: set[tuple[str, int]] = set()
    for shard_path in resolved:
        shard_digest = _sha256_file(shard_path)
        source_row_index = 0
        parquet = pq.ParquetFile(shard_path)
        for batch in parquet.iter_batches(batch_size=128, columns=["audio_filepath"]):
            audio_bytes = batch.column(0).field("bytes")
            for offset in range(batch.num_rows):
                source_key = (shard_digest, source_row_index)
                source_row_index += 1
                public = public_by_source.get(source_key)
                if public is None:
                    continue
                private = private_by_source[source_key]
                payload = audio_bytes[offset].as_py()
                if (
                    not isinstance(payload, bytes)
                    or hashlib.sha256(payload).hexdigest() != private.audio_sha256
                ):
                    raise IndicVoicesAuditError("audio changed between audit and materialization")
                record_key = str(public["record_key"])
                audio_relative = PurePosixPath("audio", record_key[:2], f"{record_key}.flac")
                reference_relative = PurePosixPath(
                    "references", record_key[:2], f"{record_key}.json"
                )
                audio_target = output_root.joinpath(*audio_relative.parts)
                reference_target = output_root.joinpath(*reference_relative.parts)
                audio_target.parent.mkdir(parents=True, exist_ok=True)
                audio_tmp = audio_target.with_suffix(".flac.tmp")
                audio_tmp.write_bytes(payload)
                audio_tmp.replace(audio_target)
                reference_target.parent.mkdir(parents=True, exist_ok=True)
                reference_tmp = reference_target.with_suffix(".json.tmp")
                reference_tmp.write_text(
                    json.dumps(
                        {
                            "english_annotations": list(private.english_annotations),
                            "transcript": private.transcript,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                reference_tmp.replace(reference_target)
                written.add(source_key)
    if written != set(public_by_source):
        raise IndicVoicesAuditError("not every audited row was materialized")

    manifest_records: list[DataRecord] = []
    for source_key, public in sorted(
        public_by_source.items(), key=lambda item: str(item[1]["record_key"])
    ):
        private = private_by_source[source_key]
        record_key = str(public["record_key"])
        audio_relative = PurePosixPath("audio", record_key[:2], f"{record_key}.flac")
        reference_relative = PurePosixPath("references", record_key[:2], f"{record_key}.json")
        languages = ("ta", "en") if private.english_annotations else (private.language,)
        manifest_records.append(
            DataRecord(
                record_id=record_key,
                dataset_id=_DATASET_ID,
                audio_path=str(audio_relative),
                audio_sha256=private.audio_sha256,
                split=DataSplit(str(public["split"])),
                speaker_id=str(public["speaker_key"]),
                session_id=str(public["session_key"]),
                duration_ms=private.duration_ms,
                languages=languages,
                transcript_path=str(reference_relative),
                metadata=(("scenario", private.scenario),),
            )
        )
    manifest = DatasetManifest(
        manifest_id=f"{_DATASET_ID}-{dataset_revision[:12]}",
        schema_version="1.0.0",
        normalization_version=NORMALIZATION_VERSION,
        sources=(
            DatasetSource(
                dataset_id=_DATASET_ID,
                title="AI4Bharat IndicVoices - Tamil",
                version=dataset_revision,
                source_uri=(
                    "https://huggingface.co/datasets/ai4bharat/IndicVoices/tree/"
                    f"{dataset_revision}/tamil"
                ),
                provenance="Pinned Tamil IndicVoices Parquet shards materialized by SwitchSure",
                license_status=EvidenceStatus.VERIFIED,
                consent_status=EvidenceStatus.VERIFIED,
                license_expression="CC-BY-4.0",
                consent_statement=(
                    "The IndicVoices study reports informed and explicit participant consent "
                    "for commercial and non-commercial speech-technology use."
                ),
            ),
        ),
        records=tuple(manifest_records),
    )
    manifest.validate(require_governance_approval=True)
    return artifact, _manifest_payload(manifest)


def write_indicvoices_artifact(path: Path, artifact: Mapping[str, object]) -> None:
    """Write an artifact atomically so failed audits cannot leave partial evidence."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def build_fidelity_review_pack(
    manifest: DatasetManifest,
    data_root: Path,
    *,
    sample_size: int = 48,
    seed: int = 20261203,
    split: DataSplit = DataSplit.VALIDATION,
) -> dict[str, object]:
    """Create a deterministic, local-only human audio/reference review pack.

    The pack contains relative paths and salted manifest record IDs, never transcript
    surfaces or audio bytes. It deliberately refuses the locked test split so review
    cannot consume the preregistered test budget.
    """

    if sample_size <= 0:
        raise IndicVoicesAuditError("sample_size must be positive")
    if split is DataSplit.TEST:
        raise IndicVoicesAuditError("human review packs cannot sample the locked test split")
    root = data_root.resolve()
    candidates = [record for record in manifest.records if record.split is split]
    if not candidates:
        raise IndicVoicesAuditError(f"manifest split {split.value!r} has no records")

    strata: dict[str, list[DataRecord]] = defaultdict(list)
    for record in candidates:
        metadata = dict(record.metadata)
        scenario = metadata.get("scenario", "unknown")
        language_key = "+".join(record.languages) or "unknown"
        strata[f"{scenario}|{language_key}"].append(record)
    for records in strata.values():
        records.sort(key=lambda item: _stable_hash([seed, item.record_id]))

    target = min(sample_size, len(candidates))
    selected: list[DataRecord] = []
    while len(selected) < target:
        progressed = False
        for key in sorted(strata):
            records = strata[key]
            if len(selected) >= target:
                break
            if records:
                selected.append(records.pop(0))
                progressed = True
        if not progressed:  # pragma: no cover - defensive invariant
            raise IndicVoicesAuditError("could not construct review sample")

    def _relative_checked(path: str) -> Path:
        candidate = (root / Path(path)).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as error:
            raise IndicVoicesAuditError(
                "manifest path escapes the materialized data root"
            ) from error
        return candidate

    items: list[dict[str, object]] = []
    for record in sorted(selected, key=lambda item: item.record_id):
        audio_path = _relative_checked(record.audio_path)
        if not audio_path.is_file():
            raise IndicVoicesAuditError(
                f"review audio is unavailable for record {record.record_id}"
            )
        if _sha256_file(audio_path) != record.audio_sha256:
            raise IndicVoicesAuditError(f"review audio hash mismatch for record {record.record_id}")
        if record.transcript_path is None:
            raise IndicVoicesAuditError(
                f"review reference is unavailable for record {record.record_id}"
            )
        reference_path = _relative_checked(record.transcript_path)
        if not reference_path.is_file():
            raise IndicVoicesAuditError(
                f"review reference is unavailable for record {record.record_id}"
            )
        try:
            reference = json.loads(reference_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise IndicVoicesAuditError(
                f"review reference is unreadable for record {record.record_id}"
            ) from error
        if not isinstance(reference, Mapping) or not isinstance(reference.get("transcript"), str):
            raise IndicVoicesAuditError(
                f"review reference has no transcript for record {record.record_id}"
            )
        metadata = dict(record.metadata)
        items.append(
            {
                "audio_path": record.audio_path,
                "audio_sha256": record.audio_sha256,
                "duration_ms": record.duration_ms,
                "languages": list(record.languages),
                "record_id": record.record_id,
                "reference_path": record.transcript_path,
                "scenario": metadata.get("scenario", "unknown"),
                "review": {
                    "audio_usable": None,
                    "english_acoustic_realized": None,
                    "notes": None,
                    "reviewer_id": None,
                    "switch_topology": None,
                    "transcript_faithful": None,
                },
            }
        )
    return {
        "dataset_manifest_hash": "sha256:" + manifest.stable_hash(),
        "generator": "switchsure_eval.indicvoices.build_fidelity_review_pack",
        "items": items,
        "privacy": {
            "contains_audio_bytes": False,
            "contains_transcripts": False,
            "contains_unsanitized_fields": False,
        },
        "review_schema_version": "1.0.0",
        "sample": {
            "candidate_count": len(candidates),
            "seed": seed,
            "split": split.value,
            "strata": sorted(strata),
        },
    }


def write_fidelity_review_pack(path: Path, pack: Mapping[str, object]) -> None:
    """Write a review pack atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(pack, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
