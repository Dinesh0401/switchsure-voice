# Encrypted worker transport operations

## Deployment contract

Install `switchsure-core[crypto]`; do not substitute a custom cipher. Provision a random 32-byte
key through a secret manager and identify it with a content-free version such as `worker-key-v3`.
Use a distinct audience and key scope per worker pool. The publisher and consumers must share an
authoritative UTC clock and a replay database visible to every consumer in that pool.

The included SQLite channel is suitable only for a protected single-host process boundary. Put its
database on an encrypted, access-controlled volume. Do not place it in a web-served directory or a
general backup set. Configure payload, capacity, and TTL limits below the API upload and job
retention limits. Never log an envelope, nonce, ciphertext, payload, key, transcript, entity value,
or backend exception.

## Consumer lifecycle

1. Fetch the opaque message ID from authenticated job metadata.
2. Open for the exact configured audience. Authentication, TTL, key lookup, and replay claim are
   mandatory; any failure leaves the job in a typed safe failure state.
3. Pass the plaintext only to the bounded worker and release local references after processing.
4. Request channel deletion and require `verified_absent=True` before reporting cleanup complete.
5. Treat deletion acknowledgement as logical database deletion only. Apply separate volume,
   snapshot, WAL, and backup retention controls.

The framework-neutral `SecurePayloadTransport.receive_and_acknowledge()` helper combines steps 2–4
for the common consume-once path. It returns plaintext only after authenticated open *and* verified
logical deletion; a deletion failure is raised as a typed safe error. Use `receive()` only when a
worker has an explicit reason to separate processing from cleanup, and keep the envelope receipt
out of logs and user-visible responses.

## Rotation and recovery

Publish with one active key. During rotation, deploy a ring containing the new active key and the
old decrypt-only key. Keep the old key no longer than maximum TTL plus clock skew and drain all old
envelopes before removal. Unknown key IDs fail closed; never retry by bypassing authentication.

On replay-capacity or channel-capacity exhaustion, stop accepting work and alert on the safe error
class. Purge only expired records. On suspected key disclosure, stop publishers and consumers,
revoke the key, delete outstanding ciphertext under the approved retention process, issue a new key
ID, and record an incident without content values. Do not claim recovered plaintext or silently
re-encrypt unauthenticated records.

## Promotion gates

Before network transport, replace SQLite with a security-reviewed shared adapter and require
authenticated workload identity, TLS/mTLS, per-job authorization, secret-manager/KMS integration,
resource isolation, tested deletion across replicas/backups, load/soak evidence, and incident
response rehearsal. AES-GCM envelope protection does not replace those controls.
