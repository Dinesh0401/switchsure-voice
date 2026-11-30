#!/usr/bin/env node

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

export const SCENARIO_IDS = Object.freeze([
  "keyboard-only-start",
  "queue-and-processing",
  "cancel",
  "timeout-and-retry",
  "typed-fallback",
  "critical-entity-review",
  "confirm-and-undo",
  "final-review",
  "zoom-200",
  "narrow-viewport",
  "reduced-motion",
  "windows-high-contrast",
  "screen-reader",
  "low-precision",
]);

export const ASSISTIVE_TECH_IDS = Object.freeze([
  "desktop-screen-reader",
  "keyboard-only",
  "windows-high-contrast",
]);

const STATUSES = new Set(["blocked", "pass", "fail"]);
const SHA256 = /^[a-f0-9]{64}$/;
const GIT_COMMIT = /^[a-f0-9]{40}$/;
const PLACEHOLDER = /^(?:blocked|none|n\/a|na|pending|tbd|todo|unknown|-)?$/i;
const HUMAN_ATTESTATION =
  "I attest that the manual observations were performed by a person on the identified release.";
const REVIEW_ATTESTATION =
  "I attest that I reviewed the manual evidence and its release identity.";

function blankResult() {
  return { status: "blocked", evidence: "", issue: "" };
}

export function createEvidenceRecord() {
  return {
    schema_version: 2,
    claim: {
      target: "WCAG 2.2 AA",
      conformance: "not-claimed",
      statement:
        "This record is release evidence, not a blanket WCAG conformance certification.",
    },
    human_attestation: {
      human_observed: false,
      tester_statement: "",
      reviewer_statement: "",
    },
    release: {
      git_commit: "",
      web_build: { artifact_id: "", sha256: "" },
      api_contract: { version: "", openapi_sha256: "" },
      tested_at_utc: "",
      tester: "",
      environment: "",
    },
    automated: {
      status: "blocked",
      command: "npm test && npm run build",
      evidence: "",
    },
    scenarios: Object.fromEntries(SCENARIO_IDS.map((id) => [id, blankResult()])),
    assistive_technology: Object.fromEntries(
      ASSISTIVE_TECH_IDS.map((id) => [
        id,
        {
          platform: "",
          browser: "",
          technology: "",
          version: "",
          ...blankResult(),
        },
      ]),
    ),
    review: {
      status: "blocked",
      reviewer: "",
      reviewed_at_utc: "",
      evidence: "",
    },
  };
}

function meaningful(value) {
  return typeof value === "string" && value.trim().length >= 3 && !PLACEHOLDER.test(value.trim());
}

function utcTimestamp(value) {
  return (
    typeof value === "string" &&
    value.endsWith("Z") &&
    !Number.isNaN(Date.parse(value)) &&
    new Date(value).toISOString() === value
  );
}

function validateResult(errors, label, result) {
  if (!result || typeof result !== "object") {
    errors.push(`${label}: missing result`);
    return;
  }
  if (!STATUSES.has(result.status)) errors.push(`${label}: invalid status`);
  if (result.status !== "pass") errors.push(`${label}: status must be pass`);
  if (!meaningful(result.evidence)) errors.push(`${label}: evidence is required`);
  if (result.status === "fail" && !meaningful(result.issue)) {
    errors.push(`${label}: a linked issue is required for failure`);
  }
}

export function validateEvidenceRecord(record, expectedCommit) {
  const errors = [];
  if (!record || typeof record !== "object") return ["record: expected a JSON object"];
  if (record.schema_version !== 2) errors.push("schema_version: expected 2");
  if (record.claim?.target !== "WCAG 2.2 AA") {
    errors.push("claim.target: expected WCAG 2.2 AA");
  }
  if (record.claim?.conformance !== "not-claimed") {
    errors.push("claim.conformance: this evidence gate must not assert WCAG conformance");
  }
  if (!meaningful(record.claim?.statement)) {
    errors.push("claim.statement: evidence scope statement is required");
  }
  if (record.human_attestation?.human_observed !== true) {
    errors.push("human_attestation.human_observed: named human observation is required");
  }
  if (record.human_attestation?.tester_statement !== HUMAN_ATTESTATION) {
    errors.push("human_attestation.tester_statement: exact tester attestation is required");
  }
  if (record.human_attestation?.reviewer_statement !== REVIEW_ATTESTATION) {
    errors.push("human_attestation.reviewer_statement: exact reviewer attestation is required");
  }

  const release = record.release;
  if (!release || typeof release !== "object") {
    errors.push("release: missing release identity");
  } else {
    if (!GIT_COMMIT.test(release.git_commit ?? "")) {
      errors.push("release.git_commit: expected an exact lowercase 40-character commit");
    }
    if (!GIT_COMMIT.test(expectedCommit ?? "")) {
      errors.push("gate.release_commit: provide an exact lowercase 40-character release commit");
    } else if (release.git_commit !== expectedCommit) {
      errors.push("release.git_commit: tested commit differs from the release commit");
    }
    if (!meaningful(release.web_build?.artifact_id)) {
      errors.push("release.web_build.artifact_id: immutable artifact identifier is required");
    }
    if (!SHA256.test(release.web_build?.sha256 ?? "")) {
      errors.push("release.web_build.sha256: expected a lowercase SHA-256 digest");
    }
    if (!meaningful(release.api_contract?.version)) {
      errors.push("release.api_contract.version: API version is required");
    }
    if (!SHA256.test(release.api_contract?.openapi_sha256 ?? "")) {
      errors.push("release.api_contract.openapi_sha256: expected a lowercase SHA-256 digest");
    }
    if (!utcTimestamp(release.tested_at_utc)) {
      errors.push("release.tested_at_utc: exact UTC timestamp is required");
    }
    if (!meaningful(release.tester)) errors.push("release.tester: named tester is required");
    if (!meaningful(release.environment)) {
      errors.push("release.environment: browser, OS, viewport, zoom, input and AT are required");
    }
  }

  validateResult(errors, "automated", record.automated);
  if (!meaningful(record.automated?.command)) errors.push("automated.command: command is required");

  for (const id of SCENARIO_IDS) {
    validateResult(errors, `scenarios.${id}`, record.scenarios?.[id]);
  }
  for (const id of ASSISTIVE_TECH_IDS) {
    const result = record.assistive_technology?.[id];
    validateResult(errors, `assistive_technology.${id}`, result);
    for (const field of ["platform", "browser", "technology", "version"]) {
      if (!meaningful(result?.[field])) {
        errors.push(`assistive_technology.${id}.${field}: required`);
      }
    }
  }

  validateResult(errors, "review", record.review);
  if (!meaningful(record.review?.reviewer)) errors.push("review.reviewer: named reviewer is required");
  if (!utcTimestamp(record.review?.reviewed_at_utc)) {
    errors.push("review.reviewed_at_utc: exact UTC timestamp is required");
  }
  return errors;
}

function parseArgs(args) {
  const options = {};
  for (let index = 0; index < args.length; index += 1) {
    const token = args[index];
    if (!token.startsWith("--")) throw new Error(`Unexpected argument: ${token}`);
    const name = token.slice(2);
    const value = args[index + 1];
    if (!value || value.startsWith("--")) throw new Error(`Missing value for --${name}`);
    options[name] = value;
    index += 1;
  }
  return options;
}

function required(options, name) {
  const value = options[name];
  if (!value) throw new Error(`--${name} is required`);
  return value;
}

function load(file) {
  return JSON.parse(readFileSync(resolve(file), "utf8"));
}

function save(file, record) {
  writeFileSync(resolve(file), `${JSON.stringify(record, null, 2)}\n`, "utf8");
}

export function recordResult(record, collection, id, update) {
  if (!STATUSES.has(update.status)) throw new Error("status must be blocked, pass, or fail");
  if (update.status === "pass" && !meaningful(update.evidence)) {
    throw new Error("passing evidence must describe an observation or durable evidence reference");
  }
  if (update.status === "fail" && !meaningful(update.issue)) {
    throw new Error("failed evidence must include a linked issue");
  }
  if (!record[collection]?.[id]) throw new Error(`Unknown ${collection} id: ${id}`);
  record[collection][id] = { ...record[collection][id], ...update };
  return record;
}

function usage() {
  return [
    "Accessibility evidence recorder (human evidence remains mandatory)",
    "",
    "  init --file <json>",
    "  release --file <json> --git-commit <sha> --web-artifact <id> --web-sha256 <sha256>",
    "          --api-version <version> --api-sha256 <sha256> --tested-at <UTC> --tester <name>",
    "          --environment <description>",
    "  automated --file <json> --status <status> --evidence <reference>",
    "  scenario --file <json> --id <scenario> --status <status> --evidence <observation> [--issue <url>]",
    "  assistive-tech --file <json> --id <matrix-row> --status <status> --evidence <observation>",
    "                  --platform <name> --browser <name> --technology <name> --version <version>",
    "                  [--issue <url>]",
    "  review --file <json> --status <status> --reviewer <name> --reviewed-at <UTC>",
    "         --evidence <reference>",
    "  attest --file <json> --human-observed true --tester-statement <exact statement>",
    "         --reviewer-statement <exact statement>",
    "  verify --file <json> --release-commit <sha>",
  ].join("\n");
}

export function runCli(argv, output = console) {
  const [command, ...rest] = argv;
  if (!command || command === "help" || command === "--help") {
    output.log(usage());
    return 0;
  }
  const options = parseArgs(rest);
  const file = required(options, "file");

  if (command === "init") {
    if (existsSync(resolve(file))) throw new Error(`Refusing to overwrite existing evidence: ${file}`);
    save(file, createEvidenceRecord());
    output.log(`Created blocked evidence template: ${file}`);
    return 0;
  }

  const record = load(file);
  if (command === "release") {
    record.release = {
      git_commit: required(options, "git-commit"),
      web_build: {
        artifact_id: required(options, "web-artifact"),
        sha256: required(options, "web-sha256"),
      },
      api_contract: {
        version: required(options, "api-version"),
        openapi_sha256: required(options, "api-sha256"),
      },
      tested_at_utc: required(options, "tested-at"),
      tester: required(options, "tester"),
      environment: required(options, "environment"),
    };
    save(file, record);
  } else if (command === "automated") {
    record.automated = {
      ...record.automated,
      status: required(options, "status"),
      evidence: required(options, "evidence"),
    };
    if (record.automated.status === "pass" && !meaningful(record.automated.evidence)) {
      throw new Error("passing automated evidence must include a durable reference");
    }
    save(file, record);
  } else if (command === "scenario") {
    recordResult(record, "scenarios", required(options, "id"), {
      status: required(options, "status"),
      evidence: required(options, "evidence"),
      issue: options.issue ?? "",
    });
    save(file, record);
  } else if (command === "assistive-tech") {
    recordResult(record, "assistive_technology", required(options, "id"), {
      status: required(options, "status"),
      evidence: required(options, "evidence"),
      issue: options.issue ?? "",
      platform: required(options, "platform"),
      browser: required(options, "browser"),
      technology: required(options, "technology"),
      version: required(options, "version"),
    });
    save(file, record);
  } else if (command === "review") {
    record.review = {
      status: required(options, "status"),
      reviewer: required(options, "reviewer"),
      reviewed_at_utc: required(options, "reviewed-at"),
      evidence: required(options, "evidence"),
    };
    validateResult([], "review", record.review);
    save(file, record);
  } else if (command === "attest") {
    if (required(options, "human-observed") !== "true") {
      throw new Error("--human-observed must be true after a named person completes the tests");
    }
    const testerStatement = required(options, "tester-statement");
    const reviewerStatement = required(options, "reviewer-statement");
    if (testerStatement !== HUMAN_ATTESTATION || reviewerStatement !== REVIEW_ATTESTATION) {
      throw new Error("manual attestation statements must exactly match the documented wording");
    }
    record.human_attestation = {
      human_observed: true,
      tester_statement: testerStatement,
      reviewer_statement: reviewerStatement,
    };
    save(file, record);
  } else if (command === "verify") {
    const expectedCommit = options["release-commit"] ?? process.env.RELEASE_COMMIT ?? process.env.GITHUB_SHA;
    const errors = validateEvidenceRecord(record, expectedCommit);
    if (errors.length > 0) {
      output.error("Accessibility release gate: BLOCKED");
      for (const error of errors) output.error(`- ${error}`);
      return 1;
    }
    output.log("Manual accessibility release evidence: COMPLETE");
    output.log("This tested-scope record is not a blanket WCAG conformance certification.");
    return 0;
  } else {
    throw new Error(`Unknown command: ${command}`);
  }
  output.log(`Updated accessibility evidence: ${file}`);
  return 0;
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  try {
    process.exitCode = runCli(process.argv.slice(2));
  } catch (error) {
    console.error(`Accessibility evidence recorder: ${error.message}`);
    process.exitCode = 2;
  }
}
