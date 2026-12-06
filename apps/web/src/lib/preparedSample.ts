import type { TranscriptAssessment } from "../types";

// Computed from SAMPLE_EVIDENCE by the Python risk policy for the standalone site.
export const preparedSample: TranscriptAssessment = {
  "transcript_id": "demo-switchsure-v1",
  "text": "எனக்கு Metformin 500 mg வேணும்",
  "action": "defer",
  "reason_codes": [
    "critical-entity:dosage"
  ],
  "calibration_status": "uncalibrated_baseline",
  "model_version": "tamil-english-demo-v1",
  "risk_model_version": "heuristic-v1",
  "policy_version": "cost-policy-v1",
  "words": [
    {
      "index": 0,
      "surface": "எனக்கு",
      "start_ms": 0,
      "end_ms": 340,
      "recognition_risk": 0.09341432634906702,
      "boundary_uncertainty": 0.4021791902022728,
      "languages": [
        {
          "code": "ta",
          "probability": 0.96
        },
        {
          "code": "en",
          "probability": 0.04
        }
      ]
    },
    {
      "index": 1,
      "surface": "Metformin",
      "start_ms": 350,
      "end_ms": 790,
      "recognition_risk": 0.33338698653750665,
      "boundary_uncertainty": 0.7601675029619656,
      "languages": [
        {
          "code": "en",
          "probability": 0.71
        },
        {
          "code": "neutral",
          "probability": 0.29
        }
      ]
    },
    {
      "index": 2,
      "surface": "500",
      "start_ms": 800,
      "end_ms": 1030,
      "recognition_risk": 0.8827155342340417,
      "boundary_uncertainty": 0.9974015885677396,
      "languages": [
        {
          "code": "neutral",
          "probability": 0.55
        },
        {
          "code": "en",
          "probability": 0.45
        }
      ]
    },
    {
      "index": 3,
      "surface": "mg",
      "start_ms": 1040,
      "end_ms": 1210,
      "recognition_risk": 0.7467189356685044,
      "boundary_uncertainty": 0.9997114417528099,
      "languages": [
        {
          "code": "en",
          "probability": 0.86
        },
        {
          "code": "ta",
          "probability": 0.14
        }
      ]
    },
    {
      "index": 4,
      "surface": "வேணும்",
      "start_ms": 1220,
      "end_ms": 1620,
      "recognition_risk": 0.1452650945365067,
      "boundary_uncertainty": 0.7014714598838974,
      "languages": [
        {
          "code": "ta",
          "probability": 0.93
        },
        {
          "code": "en",
          "probability": 0.07
        }
      ]
    }
  ],
  "entities": [
    {
      "start_word": 2,
      "end_word": 3,
      "entity_type": "dosage",
      "surface": "500 mg",
      "canonical_value": "500 mg",
      "criticality": 4,
      "preservation_risk": 0.8838883788917012
    }
  ]
};
