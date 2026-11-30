# Phase 2/3 scientific runner

Status: **execution-ready; empirical evidence remains blocked until real inputs run**.

`switchsure_eval.scientific_runs` is the fail-closed boundary between engineering
fixtures and evidence that may enter a research report. It does not download data,
approve a dataset, provision a GPU, or conduct a user study.

## Phase 2 completion contract

A run is `complete` only when all of the following are true:

- the exact dataset version has approved training, evaluation, and locked-test uses;
- license and consent evidence are verified and all four speaker/session-disjoint
  splits are present;
- every audio file exists and matches its manifest SHA-256, and every declared
  reference exists and is non-empty;
- token observations cover every split, match manifest record/speaker/session
  identity, contain gold boundary and error labels, and have unique IDs;
- the code, environment, Phase 1 artifact, and model revisions are pinned;
- exactly three distinct seeds return non-empty private evidence from the declared
  CUDA or ROCm device and runtime; and
- a locked-test run creates its one-use ledger before invoking any seed.

The public artifact hashes the full numeric observation contract and private seed
outputs. It never stores audio paths, transcripts, entity surfaces, or canonical
values. Requested device configuration alone is not GPU evidence: each seed executor
must return the device actually used as `SeedRunOutput`.

## Phase 3 completion contract

The entity benchmark requires exact selected-split coverage, pinned hypothesis
provenance, complete references, at least two speakers with gold entities, and at
least one distractor case. Counts use multiset matching so one detected value cannot
receive credit for repeated gold entities. The artifact reports paired speaker-level
bootstrap uncertainty, review burden, distractor false positives, and salted case
keys without entity content.

This runner evaluates offline behavior only. A real participant study still needs
ethics/consent approval, recruited participants, a preregistered protocol, and
human-recorded task outcomes; no software fixture can satisfy that requirement.
