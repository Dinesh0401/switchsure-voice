# API authentication and authorization

## Safe default

If `SWITCHSURE_AUTH_MODE` is absent, SwitchSure starts in `disabled` mode. Liveness and readiness
remain available, but demo and job endpoints return `authentication_unavailable`. This is deliberate:
missing deployment secrets must never make content endpoints anonymous.

## Controlled authenticated deployment

Set:

```text
SWITCHSURE_AUTH_MODE=authenticated
SWITCHSURE_API_KEYS_JSON=[{"subject_id":"pilot_user_01","token":"<high-entropy-secret>","scopes":["evidence:analyze","jobs:submit","jobs:read","jobs:cancel","jobs:retry"]}]
```

For an orchestrated deployment, mount the same JSON array as a read-only secret and set
`SWITCHSURE_API_KEYS_FILE` to its path. The inline and file settings are mutually exclusive, the
file is bounded to 256 KiB, and any missing, unreadable, oversized, or invalid secret fails startup.
Do not bake this file into an image or commit it to the repository.

Clients send `Authorization: Bearer <high-entropy-secret>`. Requirements:

- generate at least 256 bits of randomness per token;
- inject configuration from a secret manager, not a committed file or command history;
- expose the API only through TLS;
- use opaque, non-email subject IDs;
- grant only the required scopes;
- restart instances after rotation so removed tokens leave memory;
- never forward `Authorization` or `X-Job-Capability` into application logs or traces.

Supported scopes are `evidence:analyze`, `jobs:submit`, `jobs:read`, `jobs:cancel`, and `jobs:retry`.
An authenticated subject owns the jobs it creates. Access with another valid subject receives the
same `job_not_found` response as an unknown job.

## Explicit anonymous pilot

Set `SWITCHSURE_AUTH_MODE=anonymous_pilot` only for a bounded, non-account pilot. A client-generated
32–128 character `X-Job-Capability` becomes an ephemeral anonymous principal. Bearer credentials are
rejected in this mode, and capability credentials are rejected in authenticated mode.

This mode does not identify a person and is not acceptable for a public production service.

## Rate limiting

The defaults allow a burst of 60 operations and refill one operation per second for up to 10,000
tracked principals. Configure:

- `SWITCHSURE_RATE_LIMIT_CAPACITY`
- `SWITCHSURE_RATE_LIMIT_REFILL_PER_SECOND`
- `SWITCHSURE_RATE_LIMIT_MAX_PRINCIPALS`

An exhausted owner receives `429 rate_limited` with `Retry-After`. The limiter stores only a SHA-256
principal digest and token-bucket state. It is process-local; use a reviewed shared atomic adapter
before horizontal API scaling.
