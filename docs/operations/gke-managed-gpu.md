# Managed API and GPU deployment on GKE

The public entry is an HTTPS-only GKE Gateway with a Google-managed certificate. It routes
`/v1` to the authenticated API over HTTPS. A private ClusterIP carries authenticated,
encrypted inference jobs to the CUDA worker over mutual TLS. The browser pilot's static client
is a separate delivery surface. [GKE Gateway TLS](https://cloud.google.com/kubernetes-engine/docs/how-to/secure-gateway)

## Cluster and images

Use a VPC-native GKE cluster with Gateway API, network policy enforcement, Workload Identity
Federation, the managed Secret Manager CSI driver with automatic rotation, and a compatible
NVIDIA node pool. Enable the GKE metadata server on the scheduled node pools. In the
`switchsure` namespace, provision two encrypted, durable ReadWriteOncePod PVCs named
`switchsure-api-state` and `switchsure-gpu-state`. Each role has one replica with a Recreate
strategy because SQLite replay state and API jobs each have one writer. Mount the pinned
Phase 1 snapshot at the root of an operator-provisioned read-only `switchsure-model` PVC.
Keep logs, snapshots and volume access within the deployment's retention agreement.
[Secret Manager on GKE](https://cloud.google.com/secret-manager/docs/secret-manager-managed-csi-component)

Build the API using `deploy/api.Dockerfile`. Build the worker from the repository root using
`docker build -f deploy/gpu-worker.Dockerfile --build-arg CUDA_BASE="$CUDA_BASE" -t "$WORKER_TAG" .`.
Set `CUDA_BASE` to a reviewed Ubuntu 24.04 CUDA 12 runtime image with cuDNN 9, pinned by
digest. The worker uses the workspace lock for Python dependencies. Publish and scan both
images in the approved registry and take their digests for the renderer. The worker opens
its local snapshot offline. [faster-whisper GPU requirements](https://github.com/SYSTRAN/faster-whisper#gpu)

## Workload identities and secrets

Create the secret resources named in the two `SecretProviderClass` entries in
`deploy/gke/managed.yaml.in`. Grant each of the following principals
`roles/secretmanager.secretAccessor` **on its individual secrets**. Restrict Kubernetes
RBAC for creating workloads as these service accounts and for editing their deployments.
Explicitly control all clusters that share this workload identity pool.
[Workload Identity Federation for GKE](https://cloud.google.com/kubernetes-engine/docs/how-to/workload-identity)

| Kubernetes service account | Resources |
|---|---|
| `switchsure-api` | Envelope key ring, API bearer principals, worker server CA, API workload certificate and private key, API HTTPS backend certificate and private key |
| `switchsure-gpu` | Envelope key ring, API workload client CA, worker server certificate and private key |

Use the following IAM member form, substituting the project number, ID and service account.

```text
principal://iam.googleapis.com/projects/PROJECT_NUMBER/locations/global/workloadIdentityPools/PROJECT_ID.svc.id.goog/subject/ns/switchsure/sa/SERVICE_ACCOUNT
```

The worker's client trust bundle must contain a **dedicated CA that issues client
certificates only to the SwitchSure API workload**. Protect that issuance policy at the
PKI. Trusting a general corporate CA would admit other clients signed by it. The API
trusts the private server CA and checks the DNS SAN `switchsure-gpu.switchsure.svc.cluster.local`.
Keep the client and server private keys in their respective role's mounts. Use a
separate certificate and key for the API's HTTPS listener on port 8000.

The ring secret is a JSON object with string `active_key_id` and a `keys` object mapping
version IDs to base64 encodings of 32 random bytes each. Provision values directly into
Secret Manager. Where customer-managed encryption keys are required, configure the secret's
replicas to use the organization's Cloud KMS key and grant the Secret Manager service agent
access to it. The application reads a decrypted data key through the workload-scoped CSI mount.
[Cloud KMS with Secret Manager](https://cloud.google.com/secret-manager/docs/cmek)

Rotate in three stages. First publish both versions with the old active ID, then wait for
both mounts to observe the new revision before changing the active ID. Remove the old key
after all old envelopes have expired, including clock skew. The application rereads the
ring for every seal and open. Rotate TLS material and bearer principals with a coordinated
restart before expiry. Keep CA trust overlap across the rollout. Use a content-free
end-to-end request to verify the new identities and key versions.

## Render and verify

Set the public hostname's DNS and provision a Certificate Manager map entry with an ACTIVE
Google-managed certificate for that hostname. Supply the map name and full image references
containing `@sha256:` digests. The renderer only writes YAML to standard output.

```sh
python deploy/gke/render.py --project "$GCP_PROJECT" --hostname "$API_HOST" \
  --certificate-map "$CERTIFICATE_MAP" --api-image "$API_IMAGE" --worker-image "$WORKER_IMAGE" \
  > /tmp/switchsure-managed.yaml
kubectl apply --dry-run=server -f /tmp/switchsure-managed.yaml
```

The cluster administrator can apply the same reviewed manifest to the authorized cluster.
Confirm the Gateway is `Programmed`, the route is `Accepted`, and the public hostname serves
the managed certificate on 443. Verify that both CSI mounts succeed, an unrelated workload
cannot read the secrets, direct unauthenticated worker connections fail, and the authenticated
API reaches the pinned CUDA model. A TCP readiness probe indicates a listening worker. Retain
content-free evidence of an authenticated inference round trip, replay rejection and key
rotation before declaring the deployment operational.
