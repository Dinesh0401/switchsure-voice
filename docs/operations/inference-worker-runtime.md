# Inference worker runtime operations

## Scope

The bounded worker is the controlled-pilot execution boundary, not a production distributed GPU
service. It processes ephemeral payloads from `PilotJobQueue` and persists no audio, transcript,
entity, or result content. A future audio endpoint must validate media before constructing an
`AsrRequest`; this runtime does not weaken or replace the audio gateway requirements.

## Audio extension point

The validated gateway hands the worker an `AsrRequest` containing either bounded audio bytes or an
absolute temporary-file path. The command carries model-neutral decoding options and returns
`AsrEvidence`. The gateway remains responsible for content sniffing, byte/duration/channel/sample
rate policy, sandboxed decode, and deleting temporary media in a `finally` path.

For the optional faster-whisper path:

1. Provision an immutable local model snapshot outside the source tree.
2. Record its content hash or registry revision as the snapshot identifier.
3. Construct `FasterWhisperWorkerConfig` with an absolute snapshot path, safe model name, device,
   and compute type.
4. Pass `FasterWhisperWorkerAdapter.ready` as the runtime backend probe and the adapter as the
   processor.
5. Publish `WorkerVersions` for runtime, backend, model snapshot, calibrator, and policy. Use an
   explicit `not-configured` value where a component is intentionally absent.

An absent snapshot, missing optional dependency, failed model load, or probe exception is not
ready. The worker fails a leased request with the safe `model_unavailable` code and emits no
fabricated transcript.

## Lifecycle and failure behavior

| Condition | Behavior |
|---|---|
| Queue at capacity | Submission is rejected by queue backpressure |
| Worker capacity occupied | No additional lease is taken |
| Model call running | Lease is renewed at the heartbeat interval |
| Owner cancellation | Lease becomes invalid; cancellation is signalled and late output discarded |
| Deadline exceeded | Job fails `model_timeout`; late output discarded |
| Backend unavailable | Job fails `model_unavailable` without calling the processor |
| Backend exception | Job fails `inference_failed`; exception text is not retained |
| Worker drain | No new leases; in-flight calls may finish |
| Worker stop | Executor rejects new calls and readiness reports `stopped` |

Set the heartbeat interval comfortably below both the queue lease and execution timeout. Model and
native decoder calls should also enforce their own timeouts. Python cannot force-stop a running
native call safely; a timed-out call continues to occupy its bounded slot until it returns.

## Readiness and observability

Readiness is suitable for a health endpoint or scheduler probe and contains only:

- state and safe reason code;
- queue health and active/capacity counts;
- executing/capacity counts;
- runtime, backend, model, model revision, calibrator, and policy versions.

Never attach payloads, audio paths, transcript text, entity values, prompts, hotwords, file names,
tokens, or backend exception messages to logs, metrics, traces, or probe responses.

## Production promotion blockers

Before moving inference to a separate GPU process, require authenticated worker identity,
encrypted and bounded payload transport, per-job authorization, process-level hard timeouts,
GPU memory admission control, deletion verification, supply-chain attestation, external telemetry,
load/soak tests, and incident runbooks. ADR-0004 remains authoritative: the current SQLite queue is
not a cross-process content transport.

The framework-neutral encrypted envelope and single-host SQLite adapter are specified in
[ADR-0007](../adr/0007-authenticated-encrypted-worker-payloads.md) and the
[encrypted transport runbook](encrypted-worker-transport.md). They provide the application-layer
envelope primitive only; workload identity, TLS, KMS delivery, distributed replay state, and
infrastructure deletion remain deployment gates.
