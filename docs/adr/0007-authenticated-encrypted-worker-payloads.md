# ADR-0007: Authenticated encrypted worker payloads

- Status: accepted
- Date: 2026-11-30

## Context

Moving model inference to another process creates a trust boundary for raw audio, transcript
evidence, and results. The pilot metadata queue deliberately cannot carry that content. A worker
transport must reject tampering, replays, stale messages, unbounded payloads, and unverifiable
deletion without recording content in lifecycle state.

## Decision

Define framework-neutral envelope, key-provider, AEAD, replay-protector, and ciphertext-channel
ports in `switchsure-core`. The supplied adapter uses AES-256-GCM from the optional `cryptography`
extra. Protocol version, opaque message ID, key ID, audience, creation time, and expiry are
authenticated associated data. Nonces are random, TTL and sizes are bounded, and an atomic shared
replay claim occurs only after successful authentication.

Provide SQLite adapters for cross-process replay claims and bounded ciphertext storage. They are a
single-host deployment adapter, not a distributed queue or KMS. Logical deletion is acknowledged
and verified; it does not claim physical media or backup erasure. Keys are supplied by a port,
never stored in the channel, and rotation keeps old decrypt-only keys only through their maximum
envelope lifetime.

## Consequences

- Payload content and key bytes are excluded from representations and safe errors.
- Modified metadata, wrong audience, expired/future envelopes, unknown keys, replays, and capacity
  exhaustion fail closed.
- A shared symmetric key authenticates membership in its key-holding group, not a unique machine.
  Production still requires service identity/mTLS or workload identity, protected secret delivery,
  process isolation, and authorization before publication.
- SQLite logical deletion and `secure_delete` do not erase filesystem snapshots, WAL history, or
  backups; infrastructure retention must cover those layers.
