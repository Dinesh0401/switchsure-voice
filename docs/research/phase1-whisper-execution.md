# Phase 1 Whisper benchmark execution

## Current evidence status

The registered Tamil–English baseline is pending. A previous workstation smoke test loaded
the pinned model on an RTX 4050 Laptop GPU. Each benchmark host must supply the audited manifest,
approved audio, local snapshot and its own GPU evidence. The Phase 1 config pins the snapshot
tree digest to `sha256:1282821b092f9083adfdb28519965a632b6667a51dc0f1cfbd106cdf90a88ab0`.

The real run remains blocked by the exact dataset-use gate: the IndicVoices artifact is conditional
until transcript/audio fidelity and acoustic switch annotation review are completed. The runner
has been exercised against the generated four-way manifest and returns `dataset_use_not_approved`
without starting inference.

## Fail-closed runner

The runner validates governance, speaker/session separation, normalization version, selected-split
availability, audio hashes, reference availability, backend installation, and the model snapshot
hash before inference. It refuses an unpinned model and requires an explicit flag before accessing
the locked test split.

Run validation first; do not use the locked test split for setup:

```powershell
uv run python -m switchsure_eval.whisper_benchmark_cli `
  --config configs/experiments/phase1-baseline.toml `
  --manifest artifacts/manifests/indicvoices-tamil-lexical-manifest.json `
  --approvals configs/data/dataset-approvals.toml `
  --data-root data/processed/indicvoices-tamil-lexical `
  --output artifacts/benchmarks/phase1-validation.json `
  --split validation
```

Schema 1.2 includes the evaluated split and the loaded CTranslate2 device. A validation report
links its manifest, split, decoding configuration, environment lock, model revision and Git commit.
An absent manifest or approval registry produces a blocked JSON report with no predictions.

The corpus summary includes normalized and surface WER/CER, outcome counts, p50/p95 latency,
the first decoder-call latency, real-time factor, and sampled peak VRAM with its measurement
method. Timeouts and decoder failures count as empty predictions when a verified reference exists.
The report preserves their elapsed times. Missing or corrupt scoring inputs block a quality result.

Normalized WER and CER use corpus edit totals divided by reference length. The registered
95% percentile intervals resample speakers with replacement 10,000 times using the configured seed,
retaining each speaker's utterances together. Fewer than two speakers yields a null interval.
The public scenario table covers the audited `Conversation`, `Extempore` and `Read` categories.
A cell with fewer than the registered 20 scorable speakers is null. Token language, switch-region,
entity and calibration results require reviewed alignments and labels.

## Privacy behavior

References and hypotheses exist only in process memory. Artifacts contain salted record keys and
edit counts, never audio paths, record IDs, transcripts, hypotheses, or entity surfaces. Console
output contains only run status, record count, and blocker codes. Decoder errors are categorized
without persisting exception text.

## Conditions for a scientific result

1. Approve an exact version of a Tamil-English source for `code_switch_evaluation` in the
   machine-readable approval registry (and separately for `locked_test` before test access).
2. Materialize a strict manifest with verified license and consent evidence, hashes, and
   speaker/session-disjoint train, calibration, validation, and locked-test partitions.
3. Install and lock the backend environment (the current lock pins faster-whisper, PyAV, and NVML).
4. Materialize and verify the local model snapshot; the current Phase 1 config records its
   `sha256:<tree digest>`.
5. Complete the dataset-use review, then run the validation split, resolve only pipeline failures,
   and authorize the one preregistered
   locked-test access. Do not use test results to choose decoding or normalization settings.

For Phase 2, pin the SHA-256 digest of the complete validation JSON bytes after the authorized
benchmark. A fixture, blocked report, or absent human label cannot satisfy a scientific gate.
