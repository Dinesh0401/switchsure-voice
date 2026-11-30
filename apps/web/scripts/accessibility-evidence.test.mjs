import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  ASSISTIVE_TECH_IDS,
  SCENARIO_IDS,
  createEvidenceRecord,
  recordResult,
  validateEvidenceRecord,
} from "./accessibility-evidence.mjs";

const COMMIT = "a".repeat(40);
const DIGEST = "b".repeat(64);

function completedRecord() {
  const record = createEvidenceRecord();
  record.human_attestation = {
    human_observed: true,
    tester_statement:
      "I attest that the manual observations were performed by a person on the identified release.",
    reviewer_statement:
      "I attest that I reviewed the manual evidence and its release identity.",
  };
  record.release = {
    git_commit: COMMIT,
    web_build: { artifact_id: "web-build-42", sha256: DIGEST },
    api_contract: { version: "0.1.0", openapi_sha256: DIGEST },
    tested_at_utc: "2026-11-30T10:00:00.000Z",
    tester: "Named accessibility tester",
    environment: "Windows 11, Firefox 145, 1280x720, 200% zoom, keyboard and NVDA 2026.1",
  };
  record.automated = {
    status: "pass",
    command: "npm test && npm run build",
    evidence: "CI run 123456",
  };
  for (const id of SCENARIO_IDS) {
    record.scenarios[id] = { status: "pass", evidence: `Observed ${id}`, issue: "" };
  }
  for (const id of ASSISTIVE_TECH_IDS) {
    record.assistive_technology[id] = {
      platform: "Windows 11",
      browser: "Firefox 145",
      technology: id === "desktop-screen-reader" ? "NVDA" : id,
      version: "2026.1",
      status: "pass",
      evidence: `Evidence bundle for ${id}`,
      issue: "",
    };
  }
  record.review = {
    status: "pass",
    reviewer: "Named accessibility reviewer",
    reviewed_at_utc: "2026-11-30T11:00:00.000Z",
    evidence: "Signed review record 987",
  };
  return record;
}

describe("accessibility evidence release gate", () => {
  it("keeps a new record blocked", () => {
    const errors = validateEvidenceRecord(createEvidenceRecord(), COMMIT);
    assert.ok(errors.length > 20);
    assert.ok(errors.some((error) => error.includes("desktop-screen-reader")));
    assert.ok(errors.some((error) => error.includes("screen-reader")));
  });

  it("accepts a complete reviewed evidence record for the exact release commit", () => {
    assert.deepEqual(validateEvidenceRecord(completedRecord(), COMMIT), []);
  });

  it("blocks evidence collected against a different commit", () => {
    const errors = validateEvidenceRecord(completedRecord(), "c".repeat(40));
    assert.ok(errors.includes("release.git_commit: tested commit differs from the release commit"));
  });

  it("does not turn automated results into human evidence", () => {
    const record = completedRecord();
    record.human_attestation = createEvidenceRecord().human_attestation;
    const errors = validateEvidenceRecord(record, COMMIT);
    assert.ok(errors.some((error) => error.includes("named human observation")));
  });

  it("rejects a WCAG conformance claim from this release-evidence gate", () => {
    const record = completedRecord();
    record.claim.conformance = "claimed";
    const errors = validateEvidenceRecord(record, COMMIT);
    assert.ok(errors.some((error) => error.includes("must not assert WCAG conformance")));
  });

  it("refuses a passing manual result without evidence", () => {
    const record = createEvidenceRecord();
    assert.throws(
      () =>
        recordResult(record, "scenarios", "keyboard-only-start", {
          status: "pass",
          evidence: "",
          issue: "",
        }),
      /passing evidence/,
    );
  });

  it("requires a linked issue when a manual result fails", () => {
    const record = createEvidenceRecord();
    assert.throws(
      () =>
        recordResult(record, "scenarios", "keyboard-only-start", {
          status: "fail",
          evidence: "Observed missing focus",
          issue: "",
        }),
      /linked issue/,
    );
  });
});
