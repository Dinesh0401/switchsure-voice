# Deployment boundary and controlled-pilot runbook

## What is available

The repository contains two local container topologies and a managed GPU deployment integration.
The [GKE deployment](gke-managed-gpu.md) connects a Certificate Manager HTTPS Gateway, two
workload identities, Secret Manager mounts and a private mutual-TLS CUDA worker.
Rendering the integration supplies configuration. Live deployment evidence requires an authorized
cluster, hostname, certificates, immutable images, model volume and successful runtime checks.

- `deploy/compose.controlled-pilot.yaml` serves the browser and API on loopback using the explicit
  anonymous-pilot capability mode. It is for supervised, single-host evaluation only.
- `deploy/compose.authenticated-api.yaml` exposes an authenticated API on loopback and reads bearer
  principals from a mounted secret. It is intended to sit behind a separately reviewed TLS and
  identity-aware ingress.

Both topologies use a non-root API process, read-only root filesystems, dropped Linux capabilities,
bounded CPU/memory/process counts, readiness checks, a private API network where applicable, and a
durable metadata volume. Only content-free job lifecycle metadata is written to that volume.

## Controlled pilot

From the repository root on a Docker Compose host:

```powershell
docker compose -f deploy/compose.controlled-pilot.yaml build --pull
docker compose -f deploy/compose.controlled-pilot.yaml up -d
docker compose -f deploy/compose.controlled-pilot.yaml ps
```

Open `http://127.0.0.1:8080`. Do not change the bind address to a public interface. This mode does
not identify people and is not a production authentication mechanism.

## Authenticated API

Create `deploy/secrets/api_keys.json` outside source control. It must contain the JSON array defined
in `docs/api/authentication.md`. Generate each bearer secret with a cryptographically secure secret
manager, restrict file permissions to the deployment operator, and rotate it using an overlap
window that keeps old and new keys valid only as long as needed.

```powershell
docker compose -f deploy/compose.authenticated-api.yaml build --pull
docker compose -f deploy/compose.authenticated-api.yaml up -d
docker compose -f deploy/compose.authenticated-api.yaml ps
```

The authenticated topology deliberately omits the browser client. A static bearer token must never
be shipped to browser code. Public browser access requires an approved OIDC/session gateway that
maps an authenticated user to the API authorization contract.

## Promotion gates

Do not call either topology a public production deployment until all of these have evidence:

1. immutable, vulnerability-scanned image digests in the target registry;
2. managed TLS, authenticated ingress, secret rotation, and network policy;
3. shared multi-replica rate limiting and a production metadata store;
4. encrypted authenticated GPU-worker transport with deletion acknowledgement;
5. declared GPU/model readiness, bounded queue behavior, and full-service load/security tests;
6. retention, incident-response, backup/restore, and jurisdiction-specific privacy approval;
7. manual WCAG 2.2 AA keyboard, screen-reader, zoom/reflow, contrast, and non-speech review;
8. approved natural Tamil-English data and passed scientific release gates.

The present machine has no Docker daemon or NVIDIA runtime, so repository CI can validate source
and contracts but cannot honestly supply container, GPU, cloud, or human-assessment evidence.
