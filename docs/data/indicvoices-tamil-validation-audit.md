# IndicVoices Tamil validation artifact audit

## Decision

**Conditional; not approved for code-switch training, code-switch evaluation, or a locked test.**

This record covers only the two `tamil/valid` Parquet shards at immutable Hugging Face revision
`c96f9088f138cf89d419da7e8e643e1f05c00a87`. It does not cover the Tamil training shards, the
full-length recording archives, or another IndicVoices revision.

Authenticated access, the release license, collection ethics, consent evidence, the downloaded
shard hashes, and stable speaker identifiers have been checked. Two scientific admission gates
remain unresolved:

1. no reproducible audit has established which utterances contain acoustically realized
   Tamil-English switches; and
2. the delivered schema has no explicit `session_id` or `conversation_id`. We therefore use and
   validate a deterministic filename-derived recording key for this slice, but it is still a
   derived grouping assumption that requires governance review before publication.

English glosses in brackets and Latin characters in a reference are useful discovery signals, but
they are not gold acoustic code-switch labels. They must not be used to convert this decision into
an approval.

## Pinned artifact

| Item | Value |
|---|---|
| Dataset | `ai4bharat/IndicVoices`, Tamil configuration |
| Revision | `c96f9088f138cf89d419da7e8e643e1f05c00a87` |
| Audited split | upstream `valid` only |
| Rows | 5,276 |
| Duration | 8.259 hours |
| Unique non-empty speaker IDs | 553 |
| Missing speaker IDs | 0 |
| Language field | `ta` for all audited rows |

The file digests are SHA-256 over the downloaded Parquet bytes:

| Repository path | Bytes | SHA-256 |
|---|---:|---|
| `tamil/valid/valid-00000-of-00002.parquet` | 291,891,872 | `33d2561d9735cb3f62cd22cbcbc48429045952091cc1b0f68e1121ed2419396b` |
| `tamil/valid/valid-00001-of-00002.parquet` | 186,014,188 | `6f8ca2c72deba6f84023a018839c56a4cb73babf991ef9bcecff8da8394905df` |

These hashes identify the retrieved files; they do not by themselves validate individual audio
or transcript fidelity.

The deterministic lexical-English candidate audit produced 3,025 rows (5.141702 hours), 406
speakers, and 433 derived sessions. Its privacy-safe audit artifact hash is
`sha256:7e1e7351f068a18ce611fc04bf3a06eae93d84177f4c0aa186f5a114c5083b91`; the materialized
manifest is kept outside Git because it references private local audio and transcript files.
The generated partition counts are train 2,278, calibration 306, validation 210, and test 231.

## Metadata audit

The audited slice contains 2,993 `Conversation`, 1,999 `Extempore`, and 284 `Read` rows. A
metadata-only scan found:

- 3,732 rows with at least one bracketed English annotation;
- 3,025 rows with a lexical English bracket annotation (57.3347% of rows); and
- 88 rows with Latin characters in the primary `text` field.

Those counts deliberately do not claim code-switch prevalence. Bracketed annotations can be
translation/gloss metadata rather than words spoken in English, and script alone does not prove the
language or its acoustic realization. Admission requires a versioned annotation rule plus direct
audio/reference verification on an adequately sampled set.

The schema exposes `speaker_id`, `scenario`, `task_name`, demographics, quality fields, normalized
and verbatim transcripts, and `unsanitized_*` transcript fields. It does **not** expose an explicit
session or conversation identifier. For this audit, `audio_filepath.path` is validated against the
`<recording>_chunk_<N>.flac` pattern and the recording prefix is used as a derived session key. The
selected 3,025-row artifact has 406 speakers and 433 derived sessions; the four partitions are
speaker- and derived-session-disjoint. This does not prove that a filename prefix is a canonical
conversation identifier for every upstream release.

The `unsanitized_verbatim` and `unsanitized_normalized` columns are excluded from downstream
manifests and experiments pending a separate privacy/necessity review. Their presence is not
authorization to retain, publish, or model them.

## Primary-source governance evidence

- The [pinned dataset card](https://huggingface.co/datasets/ai4bharat/IndicVoices/blob/c96f9088f138cf89d419da7e8e643e1f05c00a87/README.md)
  declares CC-BY-4.0 and describes the curated audio and annotations.
- The [IndicVoices paper](https://aclanthology.org/2024.findings-acl.639/) reports Institute Ethics
  Committee review, informed and explicit participant consent, disclosure of commercial and
  non-commercial speech-technology use, participant compensation, the right to skip tasks, and PII
  safeguards. It also describes maker-checker-superchecker transcription and speaker-exclusive
  upstream train/test splitting.

The paper's upstream split procedure does not replace SwitchSure's required four-way
train/calibration/validation/locked-test speaker-and-session proof for this exact downloaded
artifact.

## Gate status

| Admission gate | Status | Evidence or blocker |
|---|---|---|
| Authenticated provider access | Pass | User-controlled Hugging Face access was granted |
| Immutable revision | Pass for audited slice | Exact commit pinned above |
| Release license | Pass | Exact-revision card declares CC-BY-4.0 |
| Collection ethics and consent basis | Pass at published-study level | Official paper, ethics section and participant instructions |
| Downloaded-file integrity | Pass for audited slice | Both validation-shard hashes recorded above |
| Stable speaker identifier | Pass for audited slice | 553 unique IDs; zero missing |
| Stable session/conversation grouping | Conditional | Derived filename key validated for this slice; upstream canonical semantics still require review |
| Acoustic Tamil-English switch labels | **Fail closed** | Only discovery proxies have been counted |
| Four-way disjoint split | Conditional | Frozen local manifest generated and hash recorded; governance approval is still pending |
| Transcript/audio fidelity sample | Pending | Requires a documented human audit |
| Complete selected-data hashes | Pending | Training shards and any later selected artifacts are outside this record |

## Required next evidence

1. Review the deterministic source-recording/session key against a sample of conversations,
   including both speakers where applicable, and retain the frozen manifest hash.
2. Write an acoustic code-switch annotation protocol covering Tamil, English, ambiguous/neutral
   tokens, borrowed words, and bracketed markup; double-annotate a sample and report agreement.
3. Audit audio/reference fidelity and privacy exclusions without consuming a future locked test.
4. Select the experiment corpus, pin every selected file hash, and create speaker- and
   derived-session-disjoint train, calibration, validation, and locked-test manifests.
5. Freeze manifest and split hashes before model training. Only then may governance review grant an
   exact use such as `code_switch_training` or `code_switch_evaluation`; `locked_test` remains a
   separate decision.
