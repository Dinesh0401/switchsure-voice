# Phase 3 focused-confirmation user-study protocol

## Status

This is a preregistration-ready protocol, not a completed user study. Recruitment, consent, ethics or
IRB determination, approved stimuli, manual accessibility evidence, and a locked power analysis are
absent. The study must remain `blocked` until those approvals exist; repository code and user
authorization cannot stand in for participant consent or institutional review.

## Question and design

The study asks whether focused confirmation that preserves competing critical-entity surfaces helps
Tamil-English bilingual users correct critical values more accurately than reviewing a plain top-1
transcript. Use a counterbalanced within-participant crossover with a balanced Latin-square order.
Participants complete matched simulated tasks in both conditions. No task may contain a real
medical, financial, identity, or access decision.

The primary outcome is participant-level exact critical-entity correction accuracy. Secondary
outcomes are completion, unresolved-entity rate, content-free review-action count, time, undo rate,
and self-reported effort. The safety outcome is high-severity incorrect acceptance. Analyze paired
participant differences with a preregistered confidence interval and report absolute counts as well
as rates. Do not select participants, tasks, thresholds, or exclusions after observing efficacy.

## Participants and sample size

Recruit adults who self-report functional Tamil-English bilingual use. Predeclare language-use and
assistive-technology strata. Include screen-reader, low-vision/zoom, motor/low-precision, and
non-assistive-technology users where recruitment permits; do not present a small convenience sample
as population fairness evidence.

Run only a non-efficacy operational pilot first. Use its variance and the minimum practically
important paired improvement to lock a power calculation, maximum sample size, exclusions, and
stopping rule before efficacy data are examined. Report recruitment flow, withdrawals, missing
trials, and every preregistered exclusion.

## Stimuli and procedure

Use rights-cleared, consent-compatible, speaker-disjoint Tamil-English stimuli with predetermined
entity type, switch proximity, acoustic band, and difficulty. Preserve source surfaces, timestamps,
alternatives, and model provenance. Randomize matched task order deterministically from the declared
seed. Give participants a practice task that is excluded from analysis.

For each task, record only opaque task/participant keys, condition, timing, action reason codes,
final correctness, review route, and accessibility configuration. Do not store typed entity values,
raw audio, transcript content, names, contact details, or free text in the analysis artifact. Consent
and recruitment contact records must live in a separately controlled system with a deletion path.

## Stop and safety rules

Pause the study for inaccessible critical controls, repeated loss of participant input, accidental
content logging, incorrect acceptance that could mislead a participant, consent withdrawal failure,
or any privacy incident. Participants may stop without penalty and request deletion under the
approved consent terms. The facilitator may explain controls but may not coach entity answers.

## Required release evidence

Before reporting a result, archive hashes for the approved protocol, consent/privacy documents,
stimulus manifest and split, UI/API/model revisions, analysis code and environment, randomization
schedule, de-identified completion ledger, exclusions, and signed review. A publication artifact
must stay blocked when any hash or approval is missing. Automated UI tests and this document do not
count as a completed human or assistive-technology study.
