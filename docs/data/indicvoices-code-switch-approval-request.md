# Exact-use approval request: IndicVoices Tamil code-switch evaluation

## Requested decision

Approve **code-switch evaluation on the pinned validation split only** for the SwitchSure Phase 1
baseline. This request does not authorize training on unreviewed shards, publication of raw audio,
or access to the locked test split. A separate decision is required for `locked_test`.

## Immutable artifact

| Field | Value |
|---|---|
| Dataset | `ai4bharat/IndicVoices`, Tamil subset |
| Provider revision | `c96f9088f138cf89d419da7e8e643e1f05c00a87` |
| Selected scope | two `tamil/valid` Parquet shards; lexical-English filter |
| Candidate rows | 3,025 |
| Candidate duration | 5.141702 hours |
| Speakers / derived sessions | 406 / 433 |
| Split counts | train 2,278; calibration 306; validation 210; test 231 |
| Privacy-safe audit hash | `sha256:7e1e7351f068a18ce611fc04bf3a06eae93d84177f4c0aa186f5a114c5083b91` |

The selected manifest is generated locally and excluded from Git because it points to private audio
and reference files. Its records are speaker- and derived-session-disjoint; the derived session key
is the filename prefix before `_chunk_N.flac`.

## Evidence attached

- exact-revision shard hashes and audit: `docs/data/indicvoices-tamil-validation-audit.md`;
- deterministic materializer and manifest loader under `packages/switchsure-eval`;
- human fidelity protocol: `docs/data/indicvoices-fidelity-audit-protocol.md`;
- pinned paper and dataset-card evidence listed in `configs/data/dataset-approvals.toml`;
- benchmark preflight artifact currently records `dataset_use_not_approved` and performs no inference.

## Conditions before approval is recorded

1. Two reviewers complete the validation-only fidelity pack and meet the predeclared thresholds.
2. Reviewers confirm that the English-bearing candidates are acoustically realized speech, with
   `unclear` cases excluded or separately reported.
3. Governance records the exact version, intended use `code_switch_evaluation`, retention policy,
   and reviewer evidence in `configs/data/dataset-approvals.toml`.
4. The manifest and split hashes are frozen; unsanitized transcript fields remain excluded.

Until these conditions are signed, the fail-closed runner must remain blocked.

## Approval record

| Role | Name/identifier | Decision | Date | Evidence hash |
|---|---|---|---|---|
| Data owner / provider terms reviewer | _pending_ | _pending_ | _pending_ | _pending_ |
| Institutional research reviewer | _pending_ | _pending_ | _pending_ | _pending_ |
| SwitchSure experiment owner | _pending_ | _pending_ | _pending_ | _pending_ |
