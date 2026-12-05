# Tamil–English boundary and word-error annotation protocol

## Scope and test protection

This protocol creates the gold evidence required by Phase 2. It is separate from the transcript
fidelity review: a bracketed English annotation is not a language label, and a model's language
posterior is not a gold boundary. Annotators work on train, calibration, and validation first.
The locked test split is frozen and remains untouched until the preregistered final comparison.

Every annotation row is tied to the frozen manifest by `record_id`, `speaker_id`, `session_id`, and
`split`. The JSONL loader rejects transcript, reference, hypothesis, and token-surface fields so
published evidence cannot leak speech content.

## Gold labels

For every aligned word/token span, annotators record:

- `language`: `ta`, `en`, or `ambiguous/neutral`;
- `is_entity`: whether the span is part of a declared entity annotation;
- `acoustic_band`: `clean`, `mild_noise`, `heavy_noise`, `overlap`, or `unclear`;
- `token_length` and the derived length band;
- `monolingual_control_eligible`: true only when the token is unambiguously monolingual and not
  within the declared switch radius;
- `nearest_boundary_distance_tokens`;
- `target_is_boundary`: true only at an adjacent non-neutral language transition;
- `target_is_error`: true when the aligned decoder output is wrong under the frozen normalization.

Boundary topology is recorded in the annotation worksheet as `inter_sentential`,
`intra_sentential`, `tag`, or `ambiguous`. Borrowed words, names, shared tokens, and unclear audio
must use `ambiguous/neutral` rather than being forced into Tamil or English.

## Agreement and adjudication

Before annotation, freeze the guide, manifest, token alignment and agreement sample. Keep the
private reviewer assignments and attestations of independent work with the study records. The
primary reviewer labels every token in the three open splits. A second reviewer independently
labels the preregistered stratified sample covering the scenarios, language directions, acoustic
bands and entity types. Both reviewers may also label the entire set. Compute Cohen's kappa on
the original judgments for token language and boundary status. Both kappas must be defined and
at least 0.80. A distinct adjudicator labels every token with a disagreement on any categorical
field. Final observations must agree with the primary sheet on undisputed tokens and with the
adjudicator on disputed tokens. Keep unresolved examples in the private review log and document
any exclusion in a new frozen manifest or alignment before scoring.

Word-error labels are generated only after the Whisper hypothesis and reference are aligned by the
versioned normalization pipeline. Reviewers do not edit hypotheses. Error labels are never used to
select a decoder on the locked test.

## Numeric JSONL contract

Each line must contain the identity and numeric fields accepted by
`switchsure_eval.research_io.load_boundary_observations`:

```json
{"example_id":"<stable-example-id>","record_id":"<manifest-record-id>","speaker_id":"<manifest-speaker-id>","session_id":"<manifest-session-id>","split":"validation","token_index":1,"language":"en","acoustic_band":"clean","token_length":4,"is_entity":false,"monolingual_control_eligible":false,"nearest_boundary_distance_tokens":0,"decoder_error_evidence":0.42,"lid_entropy":0.31,"language_transition_evidence":0.77,"timestamp_gap_ms":84.0,"hypothesis_disagreement":0.18,"target_is_boundary":true,"target_is_error":false}
```

Do not add `text`, `transcript`, `reference`, `hypothesis`, `surface`, or token strings. Keep
speaker/session IDs private to the local manifest; the scientific artifact salts them before
publication.

## Phase 2 execution gate

Development requires reviewed observations covering train, calibration and validation, approval
for the exact intended uses, and a pinned Phase 1 validation artifact. The locked test remains
sealed until separate authorization. The registered seeds are `20261123`, `20261124`, and `20261125`. Fit
calibration on calibration speakers only, select on validation, and report all three seed outputs
with speaker-level paired bootstrap intervals.

## Machine handoff check

Export one private JSONL sheet per reviewer. Each row has exactly nine fields. Include
`dataset_manifest_hash` (the prefixed stable manifest digest), pseudonymous `reviewer_id`,
`record_id`, zero-based integer `token_index`, `language`, `acoustic_band`, and the JSON
booleans `is_entity`, `target_is_boundary`, and `target_is_error`. The boundary is on the
right token of an adjacent ta/en transition. A record starts with a false boundary target, and a
neutral token interrupts adjacency. Keep audio, audio paths, text, and free-form notes out of these
sheets.

For a double-coded subset, supply the predeclared `--agreement-sample` JSON file. It contains
`dataset_manifest_hash` and a `tokens` array of objects with `record_id` and `token_index`.
Without this option both reviewers cover every observation. When reviewers disagree, add
`--adjudication` pointing to the third reviewer's categorical JSONL containing exactly the disputed
tokens. On the machine holding the approved review material, run the handoff check.

```powershell
uv run switchsure-boundary-annotation `
  --manifest artifacts/manifests/indicvoices-tamil-lexical-manifest.json `
  --observations artifacts/annotations/tamil-english-boundary.jsonl `
  --reviewer-a artifacts/annotations/reviewer-a.jsonl `
  --reviewer-b artifacts/annotations/reviewer-b.jsonl `
  --output artifacts/annotations/tamil-english-boundary-summary.json
```

The default command writes a surface-free `ready` or `blocked` decision with any input issue
codes. The review output records the two original kappas, token counts, manifest and observation
digests, and hashes of the sheets and optional sample. A `--schema-only` run with the manifest
and observations alone can reach `schema_valid`. Phase 2 requires a reviewed `ready` handoff.
