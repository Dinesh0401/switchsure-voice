# SwitchSure Voice

Uncertainty-aware multilingual speech recognition that protects critical entities at language-switch boundaries.

SwitchSure Voice is a research-to-product platform for multilingual voice accessibility. Its first research lane is Tamil-English code-switching; the architecture remains language-pair agnostic.

## Research question

> Can speech models detect uncertainty around language switching and preserve critical entities in multilingual voice tasks?

The project treats that as an empirical question. A release must demonstrate all of the following on speaker-disjoint test data:

1. calibrated word- and boundary-level uncertainty;
2. improved critical-entity preservation without unacceptable general-ASR regression;
3. a useful risk-coverage trade-off when the system asks for confirmation;
4. comparable performance across declared speaker and acoustic subgroups.

## Product promise

The interface does not silently turn low-confidence speech into high-confidence text. It shows what it heard, marks uncertain spans, preserves critical entities, and asks the user to confirm only when the expected harm justifies interruption.

## Architecture at a glance

```mermaid
flowchart LR
    A["Audio or microphone"] --> B["Audio validation and VAD"]
    B --> C["ASR candidate adapter"]
    C --> D["Token and word alignment"]
    D --> E["Switch-boundary detector"]
    D --> F["Critical-entity detector"]
    E --> G["Calibrated risk engine"]
    F --> G
    G --> H{"Decision policy"}
    H -->|accept| I["Accessible transcript"]
    H -->|review| J["Focused confirmation"]
    H -->|defer| K["Safe handoff"]
    J --> I
```

The detailed design is in [docs/architecture/system-design.md](docs/architecture/system-design.md). The measurable research contract is in [docs/research/evaluation-contract.md](docs/research/evaluation-contract.md), and the advanced mathematical approach is in [docs/research/mathematical-methods.md](docs/research/mathematical-methods.md).

## Repository layout

```text
apps/
  api/                 FastAPI delivery layer
  web/                 Accessible browser client
packages/
  switchsure-core/     Domain models, policies, ports, and orchestration
  switchsure-ml/       ASR, language-ID, entity, and calibration adapters
  switchsure-eval/     Reproducible evaluation and reporting
docs/                  Product, architecture, research, security, and ADRs
configs/               Preregistered, machine-readable experiment contracts
.agents/skills/         Repository-local agent skills
```

## Current phase

Phase 0 is complete. Phase 1 engineering now includes a fail-closed, privacy-safe Whisper benchmark
runner in addition to immutable manifests, leakage rejection, model-neutral adapters, normalization,
bootstrap intervals, and release gates. Common Voice 27 Tamil and English are approved only as real
monolingual controls; no natural Tamil-English corpus has yet passed the full access/consent and
annotation review. Therefore no real zero-shot score is claimed. See the
[execution record](docs/research/phase1-whisper-execution.md) and
[dataset decisions](docs/data/dataset-inventory.md).

Phase 2 engineering adds train-only boundary/error heads, calibration-only temperature scaling,
matched controls, a declared ablation, and an exactly three-seed runner that requires pinned real
GPU evidence. Phase 3 engineering adds Tamil-English structured-entity recognition, reversible
canonicalization, a time-aligned candidate lattice, and a privacy-redacted entity/distractor
benchmark. Both phases still require the approved real-speech study before any performance claim.
See the
[Phase 2 plan](docs/research/phase2-boundary-aware-plan.md),
[Phase 3 contract](docs/research/phase3-critical-entity-preservation.md), and
[roadmap](docs/roadmap.md).

Phase 4 engineering now has a bounded asynchronous job lifecycle, content-free durable SQLite
metadata, ephemeral payload/result retention, fail-closed bearer authentication and exact scopes,
explicit capability-scoped anonymous pilot mode, per-principal rate limiting, worker lease renewal,
a bounded model-neutral runtime, pinned-local optional faster-whisper worker wiring, privacy-safe
fixed-cardinality telemetry, a synthetic load/privacy probe, and an accessible browser flow for
queueing, polling, cancellation, retry, and typed fallback. Authenticated AES-256-GCM payload
envelopes and hardened single-host container definitions are now included. This is a pilot
foundation, not a public production deployment: real approved GPU/model evidence, workload
identity/mTLS/KMS, shared multi-replica controls, immutable scanned images, external telemetry,
load/security testing, and manual WCAG/assistive-technology review remain gated. See
the [pilot API contract](docs/api/pilot-jobs.md),
[observability contract](docs/operations/pilot-observability.md), and
[accessibility status](docs/product/accessibility-status.md).

Phase 5 engineering now includes a fail-closed publication bundle generator that produces
machine-readable evidence, a research report, model card, data card, and checksums while keeping
missing scientific evidence blocked. The current truthful artifact is not publication-ready because
the approved natural Tamil-English corpus, actual Whisper run, three-seed boundary study, and real
critical-entity evaluation are still absent. See the
[publication artifact contract](docs/research/phase5-publication-artifact.md).

The current scorer is an intentionally transparent, uncalibrated baseline. It is suitable for architecture and interaction testing, not for medical, financial, or other consequential decisions. Promotion to a real-world pilot is gated by the speaker-disjoint evaluation contract.

## Run the vertical slice

Prerequisites: Python 3.12+, [uv](https://docs.astral.sh/uv/), and Node.js 24+.

```powershell
uv sync --all-packages --locked
uv run uvicorn switchsure_api.main:app --reload
```

In a second terminal:

```powershell
Set-Location apps/web
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. The web client calls the API at `http://127.0.0.1:8000` by default; set `VITE_API_BASE_URL` to override it.

## Verify the repository

```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy .
uv run pytest --cov --cov-report=term-missing

Set-Location apps/web
npm run typecheck
npm test
npm run build
```

GitHub Actions runs the same Python and web quality gates for every pull request and push to `main`.

### Standalone transcript review

From `apps/web`, run `npm ci` and `npm run build:standalone`. Serve the
contents of `dist/` with any HTTPS static host. The sample assessment is
bundled and typed edits stay in the browser. This build has no live ASR service.

For GitHub Pages, publish the contents of that build at the root of the
`gh-pages` branch, including an empty `.nojekyll` file. Select that branch
and `/ (root)` in the repository's Pages settings. Rebuild and publish again
when the source changes.
