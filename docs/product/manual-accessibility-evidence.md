# Manual accessibility evidence record

## Status

This is the required evidence form for a controlled-pilot release. Automated `jest-axe` checks are
implemented, but the release gate remains **blocked** until a named tester completes every required
manual scenario on the release commit. An empty form is not evidence and must never be presented as
WCAG conformance.

The machine-readable companion is `accessibility-evidence.json`. Initialize or update it with
`npm run accessibility:evidence -- <command> ...` from `apps/web`, then run
`npm run accessibility:gate -- --release-commit <40-character-sha>`. The gate intentionally fails
until the named tester and reviewer add the exact human-attestation statements shown by the CLI.
Passing the gate means the declared release scope has complete evidence; it is not a blanket WCAG
conformance certification.

## Release identity

| Field | Required evidence |
|---|---|
| Git commit | Exact 40-character commit |
| Web build | Immutable artifact identifier and checksum |
| API contract | Version and OpenAPI checksum |
| Test date/time | UTC timestamp |
| Tester | Named accountable tester or approved study identifier |
| Environment | Browser, OS, viewport, zoom, input and assistive technology |

## Required scenarios

Record `pass`, `fail`, or `blocked`, the observed result, and a linked issue for every failure.

| Scenario | Expected result | Status | Evidence / issue |
|---|---|---|---|
| Keyboard-only start | Start review without pointer input; visible focus remains clear | blocked | |
| Queue and processing | State is announced once and controls remain operable | blocked | |
| Cancel | Cancel is keyboard reachable and confirmation is announced | blocked | |
| Timeout and retry | Error is associated, understandable, and retry restores progress | blocked | |
| Typed fallback | Complete the task without speech or microphone permission | blocked | |
| Critical entity review | Label, spoken surface, editable value, alternatives, and status are understandable | blocked | |
| Confirm and undo | Both actions work by keyboard and status change is announced | blocked | |
| Final review | High-stakes content is never auto-submitted | blocked | |
| 200% zoom | No information or action is lost at supported viewport width | blocked | |
| Narrow viewport | Reading and focus order stay logical without two-dimensional scrolling | blocked | |
| Reduced motion | No necessary state depends on motion | blocked | |
| Windows high contrast | Focus, controls, errors, and risk states remain distinguishable | blocked | |
| Screen reader | Headings, landmarks, live regions, controls, errors, and review queue are coherent | blocked | |
| Low precision | Targets and spacing permit completion without fine pointer control | blocked | |

## Required assistive-technology matrix

At least one supported desktop screen-reader/browser pair is mandatory. The pilot owner must
declare the supported matrix before testing rather than selecting only the combination that passes.

| Platform | Browser | Assistive technology | Version | Status | Evidence / issue |
|---|---|---|---|---|---|
| Windows | Declared supported browser | NVDA or JAWS | | blocked | |
| Keyboard only | Declared supported browser | Native keyboard | | blocked | |
| Windows high contrast | Declared supported browser | Contrast theme | | blocked | |

## Gate rule

The automated and manual gates are conjunctive. A release fails when any critical violation is
open, a required scenario is blocked, evidence is missing, or the tested commit differs from the
release commit. Product copy and reports must say “manual accessibility validation pending” until
this record is complete and reviewed.

Automated tooling may populate the automated result only. It must not set `human_observed`, tester
attestation, reviewer attestation, scenario observations, or assistive-technology observations.
Those fields are accountable human evidence, and the checked-in template keeps them blocked.
