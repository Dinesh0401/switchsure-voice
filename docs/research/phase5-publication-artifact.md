# Phase 5 publication and reproducibility artifact

## Purpose

The Phase 5 generator packages reproducibility metadata and existing scientific evidence. It does
not run a model, calculate missing metrics, or convert engineering readiness into a scientific
claim. A bundle stays blocked unless its machine checks and every product release gate pass.

The generator emits:

- `publication.json`: authoritative evidence, completeness checks, clause-level gate results, and
  final readiness booleans;
- `REPORT.md`: human report with provenance, outcomes, claims, limitations, and gate status;
- `MODEL_CARD.md`: intended use, revision, safety behavior, claims, and limitations;
- `DATA_CARD.md`: approval, license, consent, manifest, split counts/hashes, exclusions, and blind
  spots;
- `SHA256SUMS`: content digests for every preceding file.

## Current truthful status

The repository has no approved natural Tamil-English code-switch corpus or completed real Whisper,
boundary-head, and entity-preservation benchmark artifacts. Therefore a bundle representing the
current project must report those scientific claims as `unrun` or `blocked`, contain no invented
metrics, and remain non-releasable. The deterministic fixture is interface evidence only and cannot
be marked `scientific` or `complete`.

## Input contract

Start from [`configs/publication/blocked-template.json`](../../configs/publication/blocked-template.json).
Replace placeholders only with recorded evidence. Required reproducibility fields include:

- immutable git commit and a clean-repository assertion;
- SHA-256 environment lock;
- pinned model, calibrator, and policy revisions;
- exact dataset version, approval, license, verified consent, manifest hash, and non-empty
  speaker-disjoint train/calibration/validation/test split hashes;
- normalization version, reference hardware, accelerator, runtime, precision, and content-free
  command configuration;
- at least three unique seeds when any component was trained;
- privacy-reviewed, content-addressed aggregate and per-example scientific result artifacts;
- all terminal outcome counts, including missing, timeout, invalid audio, decoder failure, and
  abstention;
- a status, evidence references, and a concrete limitation for every scientific claim.

Command configuration rejects keys that could carry audio, transcript, hypothesis, entity surface,
token, secret, or password content. The bundle must contain no raw audio, transcript, hypothesis, or
critical-entity surface.

## Generate a bundle

From the repository root:

```powershell
.venv\Scripts\python.exe -m switchsure_eval.publication_cli `
  --manifest configs/publication/blocked-template.json `
  --output work/publication/phase5
```

This command still writes a blocked report so missing evidence is inspectable. CI or a release job
must add `--require-ready`; it exits with status `2` unless both publication completeness and every
release gate pass:

```powershell
.venv\Scripts\python.exe -m switchsure_eval.publication_cli `
  --manifest work/approved-publication-input.json `
  --output work/publication/release-candidate `
  --require-ready
```

## Mechanical gates

The evaluator applies the phase release gates from `switchsure_eval.experiments`. Missing metrics or
missing confidence bounds are `not_evaluable`, never zero and never a pass. A passing alternative in
an explicitly declared `any_of` gate may satisfy that gate; every other gate must pass. Publication
completeness is separately required, so passing metrics cannot compensate for missing provenance,
data governance, failure accounting, artifacts, or limitations.

Passing these engineering gates does not authorize autonomous high-stakes use. Real-user,
accessibility, privacy, security, and deployment approvals remain separate launch requirements.

