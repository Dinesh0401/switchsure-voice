# ADR-0006: Bounded model-neutral inference worker runtime

- Status: accepted
- Date: 2026-11-30

## Context

The pilot queue already keeps content-bearing payloads and results ephemeral while persisting only
safe lifecycle metadata. Model execution also needs an explicit boundary for leases, timeouts,
cancellation, concurrency, readiness, and independently versioned dependencies. Treating a thread
pool or a configured model name as a production worker would hide overload and unavailable-model
failures.

## Decision

Add a framework- and model-neutral bounded worker runtime in `switchsure-core`. It leases jobs from
the existing queue, heartbeats long-running leases, supplies a cooperative cancellation context,
enforces an execution deadline, and discards late output after cancellation or timeout. Execution
capacity is fixed. If a timed-out backend call does not stop cooperatively, that call continues to
consume its slot and readiness becomes degraded; the runtime does not queue more calls behind a
hung thread.

Readiness contains only content-free queue health, backend availability, capacity counts, safe
reason codes, and independent runtime/backend/model/calibrator/policy versions. A backend probe
exception is converted to `backend_unavailable` without exposing internal details.

The optional faster-whisper worker adapter accepts the shared `AsrRequest`/`AsrEvidence` contract.
It requires an absolute local model snapshot plus a pinned snapshot identifier. The snapshot must
exist and the optional backend must load before readiness succeeds. Audio bytes or temporary paths
remain ephemeral and never appear in status objects.

## Consequences

- Queue overload, worker saturation, missing models, timeout, cancellation, and shutdown are
  explicit states.
- Cooperative backends can stop promptly; non-cooperative native calls cannot be killed safely by
  Python threads, so their capacity remains quarantined until they return.
- This is still a modular-monolith pilot boundary. A production GPU process requires authenticated
  encrypted payload transport, process isolation, resource limits, verified deletion, and a
  separate security review.
- The runtime does not make decoder scores calibrated confidence and does not change the evidence
  contract.
