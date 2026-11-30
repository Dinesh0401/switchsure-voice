# ADR-0005: Authenticated principals and explicit anonymous pilot mode

- Status: accepted
- Date: 2026-11-30

## Context

The first pilot API treated a caller-provided job capability as both credential and owner. That
provides useful unguessability for a local anonymous trial, but it is not an authenticated identity,
cannot express permissions, and must not become the production authorization boundary.

The API also needs denial-of-service controls that do not retain tokens, transcript content, entity
values, or other high-cardinality user data in logs and metrics.

## Decision

Introduce framework-independent `Credential`, `Principal`, `Authenticator`, and
`AuthorizationPolicy` contracts in the core package. Resource ownership is the verified principal's
opaque subject, and every content-bearing endpoint requires an exact permission scope.

The API supports three explicit modes:

- `authenticated`: constant-time verification of high-entropy bearer keys loaded from a secret
  manager through deployment configuration;
- `anonymous_pilot`: the legacy job capability establishes an anonymous, ephemeral principal;
- `disabled`: the default, in which every content-bearing endpoint fails closed with a safe 503.

Anonymous capability access is unavailable unless the deployment explicitly selects
`anonymous_pilot`. Authenticated mode rejects capability headers and requires at least one valid key
configuration. Health probes remain public and content-free.

Apply a bounded token-bucket rate limit per one-way principal digest. When the identity registry is
full, reject unseen principals instead of evicting active buckets and enabling quota bypass.

## Consequences

- Cross-user job access is checked against a verified principal, while missing and unauthorized jobs
  remain indistinguishable.
- Tokens are representation-redacted, never used as metric labels, and never written to job metadata.
- The in-process limiter is safe for one API process. Multi-replica production requires a shared,
  atomic limiter preserving the same contract.
- Static bearer keys are suitable for a controlled pilot behind TLS and a secret manager. Federated
  user login or OIDC requires a separately reviewed verifier adapter and key-rotation design.
- Authentication configuration errors stop authenticated startup; absent configuration leaves only
  health endpoints usable.

