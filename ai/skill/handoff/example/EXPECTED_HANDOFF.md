# Synthetic photo-z handoff

Generated: 2026-11-30T18:00:00+03:00

Audience: next reviewing agent

Purpose: Verify one saved synthetic result without fitting a model

Project root: .

## Handoff summary

- A saved synthetic prediction is available
- No scientific quality claim is made

## 1. Current state

The prediction and its small evidence report are preserved. This is a generator example, not a scientific experiment.

## 2. Review method

Check the evidence hash and rerun only the unit tests. Do not start a fit or download.

## Artifact index

- `synthetic_report`: `evidence/report.md` — SHA256 `5fbfb313b1a64288ea292d310c7923eda51682ac7c5084923dcf257cdb253147`

## Verification

- **PASS** synthetic evidence — The report exists and its SHA256 is checked by the builder

## Constraints

- Do not treat synthetic data as a scientific result
- Do not modify the saved evidence

## Next actions

1. Read the generated HANDOFF.md
2. Run the behavioral tests
