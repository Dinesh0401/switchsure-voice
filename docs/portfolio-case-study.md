# SwitchSure Voice

**Accessibility research prototype for reviewing critical values in Tamil–English transcripts.**

In a bilingual voice interaction, a transcript can read fluently even when a number or unit is wrong. SwitchSure explores whether uncertainty around a language switch can help identify details that need user confirmation.

## Demo

The demo sends prepared Tamil–English speech-model evidence through React and a live FastAPI job queue. The policy flags the sample's `500 mg` dosage for review. The user can correct the value, confirm it, and mark the transcript reviewed using only the keyboard. A typed fallback lets users prepare a transcript without a microphone.

I verified the sample review and typed fallback in Chromium at a mobile viewport width. The tested repository revision passed 321 Python tests and 22 web tests. [CI run](https://github.com/Dinesh0401/switchsure-voice/actions/runs/47499857548)

## Engineering decisions

- **Keep the source value visible.** The review UI separates the recognized words from the user's correction and supports undo.
- **Route uncertainty into an action.** The current policy uses uncalibrated model evidence to decide when to ask for focused confirmation.
- **Keep speech content out of job metadata.** The queue persists lifecycle metadata and keeps review payloads and results ephemeral.

## Research status

The registered Whisper validation run is pending pinned audio and its audited manifest, independent fidelity review, exact dataset-use approval, and a CUDA host with the pinned model. The baseline reports WER and CER with speaker-level intervals. Measuring error around switches and critical-entity accuracy requires reviewed token and entity labels. The prepared sample establishes that the review flow works. Real-audio error rates remain unmeasured. [Benchmark status](research/evidence/2026-12-05-phase1-preflight.json) · [Experiment runbook](research/phase1-whisper-execution.md)

## Resume version

Built a Tamil–English transcript review prototype that flags critical values for confirmation. Verified the React–FastAPI flow in Chromium with keyboard-only dosage correction and typed fallback.

## Interview opener

> “SwitchSure Voice started with a simple question. When someone switches between Tamil and English mid-sentence, how do we keep a wrong number from slipping through? I can demo a sample where the system flags a dosage and the user corrects it using the keyboard. Next I want to measure how often that policy catches mistakes on human-labeled audio.”
