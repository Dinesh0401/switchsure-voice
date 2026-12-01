# Roadmap

## Phase 0 — Contracts and safe vertical slice ✅

- Freeze domain and API contracts for a risk-bearing transcript.
- Implement deterministic baseline risk aggregation and entity policy.
- Ship an accessible browser workflow using a deterministic demo adapter.
- Establish unit, contract, accessibility, and architecture checks.

## Phase 1 — Reproducible baseline study 🟡

Engineering status: manifests, leakage checks, adapter contracts, fixture-tested optional backends,
normalization, preregistration, bootstrap comparison, error taxonomy, release-gate evaluation, and a
privacy-safe fail-closed benchmark runner are implemented. Common Voice v27 Tamil/English are
approved only for monolingual controls. Scientific status: awaiting approved natural Tamil-English
data, a pinned local model snapshot, declared reference hardware, and the single locked-test run.

- Complete dataset license/consent inventory and manifests.
- Build speaker-disjoint Tamil-English and monolingual control splits.
- Integrate faster-whisper and Hugging Face Whisper evidence adapters.
- Produce zero-shot baseline, error taxonomy, and subgroup report.

## Phase 2 — Boundary-aware uncertainty

Engineering status: dependency-light class-balanced boundary/error heads, baseline ablation,
calibration-only temperature scaling, split-isolation checks, matched controls, and an exactly
three-seed fail-closed runner requiring pinned real-GPU evidence are implemented and preregistered.
Scientific status: no approved real-corpus training or three-seed GPU comparison yet.

- Annotate or derive token LID and switch boundaries.
- Train token-LID/boundary head and word-confidence estimator.
- Calibrate on held-out speakers and evaluate risk-coverage behavior.
- Run feature and calibration ablations.

## Phase 3 — Entity preservation

Engineering status: deterministic Tamil-English structured-value recognition, immutable surfaces,
reversible canonicalization, candidate-lattice evidence, conservative review routing, a strict
privacy-redacted entity/distractor benchmark, and a fail-closed human-study protocol are implemented.
Scientific status: real per-type risk and consented user-study results remain pending approved data.

- Add structured-value recognizers and multilingual span model.
- Add candidate-lattice evidence, phonetic matching, and contextual biasing.
- Evaluate distractor robustness and per-type critical-entity risk.
- Tune focused clarification policy with user studies.

## Phase 4 — Pilot-quality product

Engineering status: the modular-monolith pilot now has a bounded asynchronous queue, durable
content-free SQLite lifecycle metadata, ephemeral payload/result retention, TTL deletion, worker
leases and renewal, cancellation, retry with fresh payload, typed errors, fail-closed authenticated
principals and exact scopes, explicit anonymous-pilot mode, bounded per-principal rate limits,
fixed-cardinality content-free telemetry, a bounded model-neutral worker runtime, a pinned-local
optional faster-whisper worker adapter, a synthetic content-free load probe, accessible states,
authenticated AES-256-GCM envelopes with replay defense and deletion acknowledgement, and hardened
single-host container definitions. Pilot status: not publicly deployable yet; real approved GPU/model
evidence, workload identity/mTLS/KMS, distributed replay and rate limiting, immutable scanned images,
external telemetry, load/security tests, and manual WCAG verification remain pending.

- GPU worker and bounded queue, durable metadata, explicit retention.
- Full WCAG 2.2 AA review and assistive-technology testing.
- Security/privacy review, observability, load tests, canary evaluation.
- Add language pairs only after dataset and release gates are satisfied.

## Phase 5 — Research publication artifact

Engineering status: a fail-closed publication bundle generator now emits authoritative JSON,
human report, model card, data card, and SHA-256 manifest. It mechanically checks reproducibility
metadata and release gates, rejects content-bearing configuration, and keeps unrun or blocked claims
non-releasable. Scientific status: the current bundle is intentionally blocked because the real-data
Whisper, boundary-aware, and critical-entity studies have not run.

- Pre-register primary hypotheses and locked-test protocol.
- Release permitted code, manifests, model cards, and evaluation outputs.
- Document negative results, limitations, and deployment constraints.
