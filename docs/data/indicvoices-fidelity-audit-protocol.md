# IndicVoices Tamil audio/reference fidelity protocol

## Purpose

This protocol is the human gate before the conditional IndicVoices artifact can be approved for
code-switch evaluation. Bracketed text is a discovery signal only; it is never accepted as a gold
Tamil-English boundary label without listening to the audio.

The review uses only the validation split and a deterministic 48-item sample. The locked test split
is never opened for annotation, tuning, or adjudication.

## Reviewer procedure

Two independent human reviewers listen to every clip in the local 48-item pack and read its paired
reference. Each reviewer completes their sheet before seeing the other reviewer's labels. Use the
pack's record identifier and a pseudonymous reviewer identifier with four categorical judgments.

- `audio_usable`: `yes`, `no`, or `unclear` (audible speech, no material clipping/dropout);
- `transcript_faithful`: `yes`, `no`, or `unclear` after the declared normalization;
- `english_acoustic_realized`: `yes`, `no`, or `unclear` (English is actually spoken, not merely
  printed as a gloss or translation);
- `switch_topology`: `none`, `inter_sentential`, `intra_sentential`, `tag`, or `ambiguous`.

For existing templates, leave the optional `notes` field null. The scorer rejects free text.

The reviewer must not edit the reference, infer a missing word, or use model output as a label.
If the recording is unintelligible or the language is genuinely ambiguous, use `unclear`.

## Predeclared acceptance rule

Before inspecting outcomes, the audit passes only if:

1. at least 95% of items are `audio_usable=yes`;
2. at least 90% of items are `transcript_faithful=yes` among usable items;
3. Cohen's kappa is at least 0.80 for both `audio_usable` and
   `english_acoustic_realized`, calculated on the independent labels before adjudication.
   When both reviewers use the same single category for every clip, chance agreement equals one.
   The scorer records an undefined kappa as `null` and blocks the audit, including unanimous
   positive labels.
4. at least one usable, faithful clip contains acoustically verified English with a confirmed
   switch topology. The score reports this count. This is a minimum evidence check, and any
   benchmark coverage requirement must be assessed separately.
5. no privacy, consent, or withdrawal concern is discovered.

Failure keeps the dataset conditional and requires a new review or exclusion rule. Passing this
sample does not authorize locked-test access; it only supplies evidence for a separate exact-use
approval decision.

## Reproducible pack generation

With the locally materialized manifest and audio root:

```powershell
uv run switchsure-fidelity-review `
  --manifest artifacts/manifests/indicvoices-tamil-lexical-manifest.json `
  --data-root data/processed/indicvoices-tamil-lexical `
  --output artifacts/review/indicvoices-validation-fidelity-pack.json `
  --split validation `
  --sample-size 48 `
  --seed 20261203
```

The pack is local and ignored by Git. It contains relative paths, content hashes, salted manifest
record IDs, and blank review fields; it contains no audio bytes, transcript surfaces, or
unsanitized columns. Completed reviewer sheets must be stored beside it under the ignored
`artifacts/review/` directory and hashed before governance review.

## Machine scoring after human review

Each reviewer exports one JSONL row per `record_id` with only the categorical fields below;
the scorer rejects transcript, hypothesis, token, and audio-path fields:

```json
{"record_id":"<manifest-record-id>","reviewer_id":"reviewer-a","audio_usable":"yes","transcript_faithful":"yes","english_acoustic_realized":"yes","switch_topology":"intra_sentential","notes":null}
```

Use the registered 48-item validation pack generated with seed `20261203`. Each sheet has
one reviewer identifier, and both sheets must cover exactly the pack's record IDs. For each
disputed record, an independent third reviewer resolves the disputed fields in
`indicvoices-validation-fidelity-pack-adjudication.jsonl`. The adjudication row preserves every
field on which the original reviewers agreed. Only the original judgments enter agreement metrics.
After the human review and privacy/consent check, run:

```powershell
uv run switchsure-fidelity-score `
  --pack artifacts/review/indicvoices-validation-fidelity-pack.json `
  --reviewer-a artifacts/review/indicvoices-reviewer-a.jsonl `
  --reviewer-b artifacts/review/indicvoices-reviewer-b.jsonl `
  --output artifacts/review/indicvoices-validation-fidelity-score.json `
  --privacy-consent-clear
```

The score records SHA-256 hashes of the exact pack and sheets used, including adjudication
when applicable. Version 3 reports null for unavailable measurements. Exit code 0 means the
human labels meet the thresholds. Exit code 3 means at least one threshold or clearance check
failed. For missing or malformed inputs, the CLI returns 2 and replaces any previous score at the
requested output path with a blocked record. Input filenames, record identifiers, and reviewer
identifiers stay private. A pass supplies evidence for a separate exact-use decision.
