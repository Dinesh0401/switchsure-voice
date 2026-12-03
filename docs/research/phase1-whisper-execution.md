# Phase 1 Whisper benchmark execution

## Current evidence status

No registered Tamil-English Whisper score has been produced in this workspace yet. The execution
stack is now ready: the pinned faster-whisper large-v3-turbo snapshot is available locally at
`artifacts/models/large-v3-turbo/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf` with content hash
`sha256:1282821b092f9083adfdb28519965a632b6667a51dc0f1cfbd106cdf90a88ab0`, and the environment
has a CUDA-capable NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB) with NVML telemetry. A one-file
CUDA load/inference smoke test passed, but it is interface evidence only and must never be
reported as model quality.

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

The JSON artifact captures the git commit, environment-lock hash, dataset/split hashes, model ID
and revision, decoding configuration hash, hardware, backend version, failures, normalized and
surface WER, normalized CER, p50/p95/cold-start latency, real-time factor, and peak process memory
when the operating system exposes it.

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

The runner currently reports corpus-level recognition and systems metrics. Switch-region, entity,
subgroup, uncertainty, and confidence-interval reports require the approved alignment/entity
annotations declared in the evaluation contract; absent annotations remain explicitly unevaluable.
