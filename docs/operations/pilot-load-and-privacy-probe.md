# Controlled-pilot load and privacy probe

## Purpose

The pilot probe verifies the deployed asynchronous job lifecycle under bounded concurrent load. It
uses only a fixed synthetic word, never reads audio, and emits only aggregate lifecycle counts,
safe error classes, latency percentiles, and total poll count. It does not emit capabilities, job
identifiers, transcript results, or per-request traces.

This is an engineering readiness probe. It is not the Whisper benchmark, a scientific evaluation,
or a substitute for a professionally scoped security test.

## Safe execution

Start with low concurrency against a dedicated pilot environment:

```powershell
$env:SWITCHSURE_PROBE_BEARER_TOKEN = '<read from the approved secret manager>'
uv run switchsure-pilot-probe `
  --base-url https://pilot.example.org `
  --requests 20 `
  --concurrency 4 `
  --timeout-seconds 10 `
  --acknowledge-synthetic-only
```

The bearer credential is accepted only through the named environment variable so it is not exposed
in process arguments. For an explicitly configured anonymous pilot, add
`--auth-mode anonymous_pilot`; each synthetic lifecycle then uses a fresh random capability.

The acknowledgement flag is mandatory. Request count, concurrency, timeouts, and poll intervals
have hard upper and lower bounds. Operators must coordinate higher-load runs, monitor queue depth,
and stop if availability for pilot users degrades.

## Acceptance record

Record the following without copying request or response content:

- deployment revision and environment name;
- UTC start and end time;
- declared request/concurrency configuration;
- aggregate JSON report;
- API, worker, model, and policy version;
- queue capacity and worker concurrency;
- reference hardware;
- any safe error-class counts and incident link.

A smoke run is acceptable only when all requests succeed and readiness remains healthy. A capacity
run may intentionally observe typed `queue_full` responses; that expectation must be declared
before the run. Transport errors, unknown errors, content in telemetry, or unbounded resource growth
fail the gate.

## Privacy assertions

Before every pilot release, verify that:

1. output contains no job IDs, capability values, transcript text, or result objects;
2. application logs contain no fixture surface text or submitted evidence;
3. metrics remain fixed-cardinality as request volume increases;
4. expired job metadata and all ephemeral results are removed;
5. cross-owner access returns the same safe not-found response as an unknown job.
