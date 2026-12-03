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

Two reviewers independently label a stratified sample covering all scenarios, language directions,
acoustic bands, and entity status. Before looking at model metrics, freeze the label guide and
measure Cohen's kappa for token language and boundary labels. Target agreement is kappa >= 0.80;
disagreements are adjudicated by a third reviewer or a predeclared adjudicator. The adjudicated
labels are then applied to the remaining non-test splits. Any unresolved label remains `unclear` and
is excluded from a claim denominator rather than silently relabeled.

Word-error labels are generated only after the Whisper hypothesis and reference are aligned by the
versioned normalization pipeline. Reviewers do not edit hypotheses. Error labels are never used to
select a decoder on the locked test.

## Numeric JSONL contract

Each line must contain the identity and numeric fields accepted by
`switchsure_eval.research_io.load_boundary_observations`:

```json
{"example_id":"<stable-example-id>","record_id":"<manifest-record-id>","speaker_id":"<manifest-speaker-id>","session_id":"<manifest-session-id>","split":"validation","token_index":0,"language":"en","acoustic_band":"clean","token_length":4,"is_entity":false,"monolingual_control_eligible":false,"nearest_boundary_distance_tokens":0,"decoder_error_evidence":0.42,"lid_entropy":0.31,"language_transition_evidence":0.77,"timestamp_gap_ms":84.0,"hypothesis_disagreement":0.18,"target_is_boundary":true,"target_is_error":false}
```

Do not add `text`, `transcript`, `reference`, `hypothesis`, `surface`, or token strings. Keep
speaker/session IDs private to the local manifest; the scientific artifact salts them before
publication.

## Phase 2 execution gate

Training may start only when all four splits have non-empty, validated observations; the exact
dataset-use approval is recorded; the Phase 1 validation artifact hash is pinned; and the locked
test ledger is untouched. The registered seeds are `20261123`, `20261124`, and `20261125`. Fit
calibration on calibration speakers only, select on validation, and report all three seed outputs
with speaker-level paired bootstrap intervals.

## Machine handoff check

After the human JSONL handoff is complete, validate it against the frozen manifest before any
training or inference:

```powershell
uv run switchsure-boundary-annotation `
  --manifest artifacts/manifests/indicvoices-tamil-lexical-manifest.json `
  --observations artifacts/annotations/tamil-english-boundary.jsonl `
  --output artifacts/annotations/tamil-english-boundary-summary.json
```

The validator checks manifest identity, speaker/session/split isolation, protocol language and
acoustic labels, complete boundary/error gold labels, and bilingual coverage. It rejects locked
test rows unless `--allow-locked-test` is explicitly supplied. A blocked summary is still written
for auditability; no labels are inferred and no model run starts from a blocked handoff.
