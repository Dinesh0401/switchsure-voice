# Phase 2/3 scientific runner

Registered Phase 2 development uses train, calibration and validation. The manifest retains the
reserved test identities for cross-split leakage checks. Development requires no test-use approval,
test observations, test audio or test references. The CLI has no locked-test option.

## Phase 2 validation command

Use the reviewed manifest, private gold handoff, two completed reviewer sheets and the digest
recorded for the actual Phase 1 validation artifact. The CUDA host needs the locked
`switchsure-eval[phase2-cuda]` environment and a compatible NVIDIA driver and CUDA 12 toolkit.
From the project root, run the following after substituting the recorded digest and registered
GPU name. Omitting `--run` performs the same data and evidence preflight without training.

```bash
uv run --project packages/switchsure-eval --extra phase2-cuda switchsure-phase2 \
  --manifest artifacts/manifests/indicvoices-tamil-lexical-manifest.json \
  --data-root data/processed/indicvoices-tamil-lexical \
  --observations artifacts/annotations/tamil-english-boundary.jsonl \
  --reviewer-a artifacts/annotations/reviewer-a.jsonl \
  --reviewer-b artifacts/annotations/reviewer-b.jsonl \
  --phase1-evidence artifacts/benchmarks/phase1-validation.json \
  --phase1-sha256 "$PHASE1_EVIDENCE_SHA256" --reference-accelerator "$REFERENCE_GPU" \
  --output artifacts/benchmarks/phase2-validation.json --run
```

Supply `--agreement-sample` for a frozen secondary-review subset and `--adjudication` for any
disagreements, as specified in the boundary annotation protocol. The runner checks the file
digest, completed GPU Whisper provenance, full validation record-key coverage and measured
recognition metrics. It verifies the scope-specific training/evaluation approvals, complete
reviewed development records and token features against the adjudicated observation hash.
Missing inputs produce a blocked JSON decision with no seed metrics.

The three registered seeds are 20261123, 20261124 and 20261125. Each shuffles the assignment
of training speakers to five out-of-fold partitions. The matched baseline and boundary-aware
regularized logistic heads use the same fixed full-batch optimizer. CuPy runs the optimizer on
the declared GPU. Temperature scaling runs only on the calibration speakers. The evaluator
withholds held-out targets from the prediction callback and checks every validation token
has exactly one paired prediction. Use the three validation comparisons together for model
selection. A final test comparison requires separate authorization.

Each seed reports AURC, NLL, Brier, adaptive ECE, maximum calibration error, selective risk at
the attainable 50/75/90/95/100 percent coverages, and boundary precision, recall, F1 and F1
within one token. Equal-risk ties use expected loss at each prefix. Precision, recall and F1
with empty denominators are JSON null. The paired 95% interval uses 10,000 speaker resamples
for the difference between mean within-speaker AURCs (boundary-aware minus baseline). Corpus
AURC is reported separately. Model fitting and corpus measurements require reviewed inputs
and hardware. Synthetic fixtures exercise these contracts only in the test suite.

## Phase 3 completion contract

The entity benchmark requires exact selected-split coverage, pinned hypothesis
provenance, complete references, at least two speakers with gold entities, and at
least one distractor case. Counts use multiset matching so one detected value cannot
receive credit for repeated gold entities. The artifact reports paired speaker-level
bootstrap uncertainty, review burden, distractor false positives, and salted case
keys without entity content.

This runner evaluates offline behavior only. A real participant study still needs
ethics/consent approval, recruited participants, a preregistered protocol, and
human-recorded task outcomes; no software fixture can satisfy that requirement.
