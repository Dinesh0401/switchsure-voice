import { useEffect, useMemo, useState } from "react";

import { Signal, VoiceArt } from "./VoiceArt";
import { SAMPLE_EVIDENCE } from "./lib/sample";
import { useEvidenceJob } from "./lib/useEvidenceJob";
import type { EntityAssessment, TranscriptAssessment, WordAssessment } from "./types";

const ENTITY_LABELS: Record<string, string> = {
  dosage: "dosage",
  medication: "medicine name",
  phone: "phone number",
  email: "email address",
  identifier: "reference number",
  date: "date",
  time: "time",
  money: "amount",
};

function languageName(code: string): string {
  const names: Record<string, string> = {
    ta: "Tamil",
    en: "English",
    neutral: "Language-neutral",
  };
  return names[code] ?? code.toUpperCase();
}

function dominantLanguage(word: WordAssessment): string {
  const best = [...word.languages].sort((left, right) => right.probability - left.probability)[0];
  return best ? languageName(best.code) : "Language not identified";
}

function wordState(word: WordAssessment): "clear" | "check" | "uncertain" {
  if (word.recognition_risk >= 0.55) return "uncertain";
  if (word.recognition_risk >= 0.25 || word.boundary_uncertainty >= 0.8) return "check";
  return "clear";
}

function actionCopy(result: TranscriptAssessment): { eyebrow: string; heading: string; body: string } {
  const count = result.entities.length;
  if (result.action === "defer") {
    return {
      eyebrow: "More input needed",
      heading:
        count > 0
          ? "Please repeat or type the critical detail"
          : "Please repeat or type the uncertain words",
      body:
        count > 0
          ? "The available evidence is not strong enough to safely accept this value."
          : "The available evidence is not strong enough to safely accept this transcript.",
    };
  }
  if (result.action === "review") {
    return {
      eyebrow: "Focused review",
      heading:
        count > 0
          ? `Please check ${count} critical ${count === 1 ? "detail" : "details"}`
          : "Please check the uncertain transcript",
      body:
        count > 0
          ? "The rest of the transcript stays visible while you confirm only the part that matters."
          : "No critical entity was detected, but the overall evidence still needs your review.",
    };
  }
  return {
    eyebrow: "No critical review triggered",
    heading: "The transcript is ready for your review",
    body: "Read the text once before using it. SwitchSure never submits it automatically.",
  };
}

export function App({ preparedSample }: { preparedSample?: TranscriptAssessment } = {}) {
  const reviewJob = useEvidenceJob(SAMPLE_EVIDENCE, preparedSample);
  const result = reviewJob.result;
  const [entityDrafts, setEntityDrafts] = useState<Record<number, string>>({});
  const [confirmedEntities, setConfirmedEntities] = useState<Set<number>>(new Set());
  const [transcriptDraft, setTranscriptDraft] = useState("");
  const [finalized, setFinalized] = useState(false);
  const [typedReady, setTypedReady] = useState(false);

  const action = useMemo(() => (result ? actionCopy(result) : null), [result]);

  useEffect(() => {
    if (!result) return;
    setTranscriptDraft(result.text);
    setEntityDrafts(
      Object.fromEntries(result.entities.map((entity, index) => [index, entity.surface])),
    );
    setConfirmedEntities(new Set());
    setFinalized(false);
    setTypedReady(false);
    document.getElementById("review-title")?.focus();
  }, [result]);

  async function runReview() {
    setFinalized(false);
    setTypedReady(false);
    await reviewJob.submit();
  }

  const jobIsActive =
    reviewJob.state === "submitting" ||
    reviewJob.state === "queued" ||
    reviewJob.state === "running";

  const jobAnnouncement = {
    idle: "",
    submitting: "Sending the sample for a private temporary review.",
    queued: "The sample is queued and waiting to be checked.",
    running: "The sample is being checked.",
    succeeded: action?.heading ?? "The sample check is complete.",
    failed: reviewJob.error,
    cancelled: "The sample check was cancelled.",
  }[reviewJob.state];

  function updateEntity(index: number, value: string) {
    setEntityDrafts((current) => ({ ...current, [index]: value }));
    setConfirmedEntities((current) => {
      const next = new Set(current);
      next.delete(index);
      return next;
    });
    setFinalized(false);
  }

  function confirmEntity(index: number) {
    setConfirmedEntities((current) => new Set(current).add(index));
    setFinalized(false);
  }

  function undoEntity(index: number) {
    setConfirmedEntities((current) => {
      const next = new Set(current);
      next.delete(index);
      return next;
    });
    setFinalized(false);
  }

  const allCriticalConfirmed =
    !result || result.entities.length === 0 || confirmedEntities.size === result.entities.length;

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>
      <header className="site-header">
        <a className="brand" href="#top" aria-label="SwitchSure Voice home">
          <span className="brand-mark" aria-hidden="true">
            <span />
            <span />
            <span />
          </span>
          <span>
            <strong>SwitchSure</strong>
            <small>Voice</small>
          </span>
        </a>
        <nav aria-label="Main">
          <a href="#how-it-works">How it works</a>
          <a href="https://github.com/Dinesh0401/switchsure-voice">
            GitHub <span aria-hidden="true">↗</span>
          </a>
        </nav>
      </header>

      <main id="main-content">
        <section className="hero" id="top" aria-labelledby="hero-title">
          <div className="hero-copy">
            <p className="eyebrow">Tamil + English</p>
            <h1 id="hero-title">Two languages. <em>One transcript.</em></h1>
            <p className="hero-lede">
              When you switch languages, even a single digit can change the meaning.
              SwitchSure flags details worth a second look.
            </p>
            <div className="hero-actions">
              <button
                className="primary-button"
                type="button"
                onClick={runReview}
                disabled={jobIsActive}
              >
                {jobIsActive ? "Checking sample…" : "Check Tamil–English sample"}
              </button>
              <a className="text-link" href={result ? "#review-title" : "#typed-fallback"}>
                {result ? "View review" : "Type instead"} <span aria-hidden="true">↓</span>
              </a>
            </div>
            <p className="prototype-note">
              Explore a prepared example. No microphone needed.
            </p>
          </div>

          <VoiceArt />
        </section>

        <div className="live-region" aria-live="polite" aria-atomic="true">
          {jobAnnouncement}
          {finalized && "Transcript marked as reviewed."}
          {typedReady && "Typed transcript is ready for your review."}
        </div>

        {jobIsActive && (
          <section className="job-panel" aria-labelledby="job-heading" aria-busy="true">
            <div>
              <p className="card-kicker">Temporary private job</p>
              <h2 id="job-heading">
                {reviewJob.state === "queued"
                  ? "Waiting for an available checker"
                  : reviewJob.state === "running"
                    ? "Checking the sample"
                    : "Sending the sample"}
              </h2>
              <p>
                {reviewJob.state === "queued"
                  ? "Your place is saved. You can cancel without losing anything stored on this page."
                  : "The evidence is kept only for this temporary review."}
              </p>
            </div>
            {reviewJob.canCancel && (
              <button className="secondary-button" type="button" onClick={reviewJob.cancel}>
                Cancel check
              </button>
            )}
          </section>
        )}

        {reviewJob.state === "failed" && (
          <section className="error-panel" role="alert" aria-labelledby="error-heading">
            <div>
              <p className="card-kicker">Check stopped</p>
              <h2 id="error-heading">We could not check the sample</h2>
              <p>{reviewJob.error}</p>
              <a className="text-link" href="#typed-fallback">Type the transcript instead</a>
            </div>
            {reviewJob.retryable && (
              <button className="secondary-button" type="button" onClick={reviewJob.retry}>
                Try again
              </button>
            )}
          </section>
        )}

        {reviewJob.state === "cancelled" && (
          <section className="job-panel" aria-labelledby="cancelled-heading">
            <div>
              <p className="card-kicker">Cancelled</p>
              <h2 id="cancelled-heading">The sample check was cancelled</h2>
              <p>No result was created. You can start again or continue by typing.</p>
            </div>
            <button className="secondary-button" type="button" onClick={runReview}>
              Start again
            </button>
          </section>
        )}

        {reviewJob.state !== "succeeded" && (
          <section className="typed-entry" id="typed-fallback" aria-labelledby="typed-title">
            <p className="card-kicker">Speech-free path</p>
            <h2 id="typed-title">Type the transcript instead</h2>
            <p id="typed-entry-help">
              This stays in this page only. It is not sent automatically.
            </p>
            <textarea
              id="typed-entry-text"
              aria-label="Typed transcript"
              aria-describedby="typed-entry-help"
              rows={4}
              value={transcriptDraft}
              onChange={(event) => {
                setTranscriptDraft(event.target.value);
                setTypedReady(false);
              }}
            />
            <button
              className="primary-button"
              type="button"
              disabled={!transcriptDraft.trim() || typedReady}
              onClick={() => setTypedReady(true)}
            >
              {typedReady ? "Typed transcript ready" : "Use typed transcript"}
            </button>
          </section>
        )}

        {result && reviewJob.state === "succeeded" && action && (
          <section className="review-workspace" aria-labelledby="review-title">
            <div className={`decision-banner decision-${result.action}`}>
              <div className="decision-icon" aria-hidden="true">
                {result.action === "accept" ? "✓" : result.action === "review" ? "!" : "↻"}
              </div>
              <div>
                <p className="card-kicker">{action.eyebrow}</p>
                <h2 id="review-title" tabIndex={-1}>{action.heading}</h2>
                <p>{action.body}</p>
              </div>
            </div>

            {result.calibration_status === "uncalibrated_baseline" && (
              <p className="research-warning">
                <strong>Research preview:</strong> the current risk scorer is transparent but not
                yet calibrated on speaker-disjoint Tamil–English data. Do not use this build for a
                real medical or financial decision.
              </p>
            )}

            <div className="workspace-grid">
              <article className="transcript-panel" aria-labelledby="transcript-title">
                <div className="panel-heading">
                  <div>
                    <p className="card-kicker">Transcript evidence</p>
                    <h3 id="transcript-title">What SwitchSure heard</h3>
                  </div>
                  <div className="legend" aria-label="Transcript key">
                    <span><i className="legend-clear" />Clear</span>
                    <span><i className="legend-check" />Check</span>
                    <span><i className="legend-uncertain" />Uncertain</span>
                  </div>
                </div>

                <p className="screen-reader-only">{result.text}</p>
                <div className="word-line" aria-hidden="true">
                  {result.words.map((word) => (
                    <span className={`word-token word-${wordState(word)}`} key={word.index}>
                      <span>{word.surface}</span>
                      <small>{dominantLanguage(word)}</small>
                    </span>
                  ))}
                </div>

                <div className="typed-fallback">
                  <label htmlFor="transcript-edit">Edit the full transcript</label>
                  <p id="transcript-edit-help">
                    Typing is always available as an equal alternative to speech.
                  </p>
                  <textarea
                    id="transcript-edit"
                    aria-describedby="transcript-edit-help"
                    rows={4}
                    value={transcriptDraft}
                    onChange={(event) => {
                      setTranscriptDraft(event.target.value);
                      setFinalized(false);
                    }}
                  />
                </div>
              </article>

              <aside className="review-queue" aria-labelledby="queue-title">
                <div className="panel-heading compact-heading">
                  <div>
                    <p className="card-kicker">Critical detail queue</p>
                    <h3 id="queue-title">Confirm before use</h3>
                  </div>
                  <span className="count-badge">{result.entities.length}</span>
                </div>

                {result.entities.length === 0 ? (
                  <p className="empty-state">No structured critical value was detected.</p>
                ) : (
                  <ol className="entity-list">
                    {result.entities.map((entity, index) => (
                      <EntityReview
                        key={`${entity.entity_type}-${entity.start_word}`}
                        entity={entity}
                        index={index}
                        value={entityDrafts[index] ?? entity.surface}
                        confirmed={confirmedEntities.has(index)}
                        onChange={updateEntity}
                        onConfirm={confirmEntity}
                        onUndo={undoEntity}
                      />
                    ))}
                  </ol>
                )}
              </aside>
            </div>

            <div className="review-footer">
              <p>
                {allCriticalConfirmed
                  ? "Critical details checked. Read the full transcript once before marking it reviewed."
                  : "Confirm each critical detail, or type a correction before continuing."}
              </p>
              <button
                className="primary-button"
                type="button"
                disabled={!allCriticalConfirmed || finalized}
                onClick={() => setFinalized(true)}
              >
                {finalized ? "Reviewed" : "Mark transcript reviewed"}
              </button>
            </div>
          </section>
        )}

        <section className="how-it-works" id="how-it-works" aria-labelledby="how-title">
          <p className="eyebrow">How it works</p>
          <h2 id="how-title">What gets flagged?</h2>
          <div className="method-grid">
            <article>
              <h3>Language switches</h3>
              <p>Check where the speaker moves between Tamil and English in the sample.</p>
            </article>
            <article>
              <h3>Uncertain words</h3>
              <p>See which words may have been misheard and read them in context.</p>
            </article>
            <article>
              <h3>Critical details</h3>
              <p>Check the highlighted dosage, correct it if needed, and confirm your choice.</p>
            </article>
          </div>
        </section>
        {preparedSample && (
          <section className="signal-chapter" aria-labelledby="signal-chapter-heading">
            <div>
              <h2 id="signal-chapter-heading">One digit can change the meaning.</h2>
              <p>In this example the speaker switches from Tamil to English. Check the number
                and its unit together before you confirm the transcript.</p>
            </div>
            <Signal />
          </section>
        )}
      </main>

      <footer className="site-footer">
        <p>SwitchSure Voice · Accessibility research</p>
        <a href="#top">Back to top ↑</a>
      </footer>
    </div>
  );
}

interface EntityReviewProps {
  entity: EntityAssessment;
  index: number;
  value: string;
  confirmed: boolean;
  onChange: (index: number, value: string) => void;
  onConfirm: (index: number) => void;
  onUndo: (index: number) => void;
}

function EntityReview({
  entity,
  index,
  value,
  confirmed,
  onChange,
  onConfirm,
  onUndo,
}: EntityReviewProps) {
  const label = ENTITY_LABELS[entity.entity_type] ?? entity.entity_type.replaceAll("_", " ");
  const inputId = `entity-${index}`;
  const helpId = `${inputId}-help`;

  return (
    <li className={confirmed ? "entity-card entity-confirmed" : "entity-card"}>
      <div className="entity-card-heading">
        <span className="entity-type">{label}</span>
        <span className="entity-status">{confirmed ? "Confirmed" : "Needs your check"}</span>
      </div>
      <label htmlFor={inputId}>Check {label}</label>
      <input
        id={inputId}
        aria-describedby={helpId}
        value={value}
        onChange={(event) => onChange(index, event.target.value)}
      />
      <p id={helpId}>Keep the spoken value or type the correct one.</p>
      <div className="entity-actions">
        {confirmed ? (
          <button className="undo-button" type="button" onClick={() => onUndo(index)}>
            Undo confirmation
          </button>
        ) : (
          <button
            className="confirm-button"
            type="button"
            onClick={() => onConfirm(index)}
            disabled={!value.trim()}
          >
            Confirm {label}
          </button>
        )}
      </div>
    </li>
  );
}
