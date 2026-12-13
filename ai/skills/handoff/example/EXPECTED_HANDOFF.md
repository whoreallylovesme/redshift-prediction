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

## Experiment registry

### synthetic saved prediction

- status: **COMPLETE**
- run: `example/synthetic-run`
- recipe: frozen synthetic prediction, no fitting
- result: saved evidence only; no scientific quality claim
- reuse: read the saved evidence
- do_not_repeat=true
- evidence: `synthetic_report`

## Data assets

### synthetic evidence table

- status: **VERIFIED**
- location: `example/evidence`
- coverage: one tiny report
- notes: no calibrated images or large arrays
- evidence: `synthetic_report`

## Source map

- `evidence/report.md` — synthetic evidence source; location=`project`; SHA256 `5fbfb313b1a64288ea292d310c7923eda51682ac7c5084923dcf257cdb253147`

## Operational state

```json
{
  "active_background_tasks": 0,
  "notes": [
    "no background workers or large payloads"
  ],
  "own_workers": [],
  "pending": [
    "None"
  ],
  "server_paths": [
    "not used in synthetic example"
  ]
}
```

## Chronology

- **2026-11-30** — synthetic evidence prepared and hashed Evidence: `synthetic_report`

## Dialogue archive

- artifact: `dialogue_dump`
- path: `dialogue.jsonl`
- SHA256: `361ae54dd60993be38489cd38117c4b82b78e9ed3bd18aa3e47744370e7a9333`
- events/records: 1
- redactions: 0
- coverage: complete synthetic dialogue record

## Artifact index

- `dialogue_dump`: `dialogue.jsonl` — SHA256 `361ae54dd60993be38489cd38117c4b82b78e9ed3bd18aa3e47744370e7a9333`
- `synthetic_report`: `evidence/report.md` — SHA256 `5fbfb313b1a64288ea292d310c7923eda51682ac7c5084923dcf257cdb253147`

## Verification

- **PASS** synthetic evidence — The report exists and its SHA256 is checked by the builder

## Constraints

- Do not treat synthetic data as a scientific result
- Do not modify the saved evidence

## Next actions

1. Read the generated HANDOFF.md
2. Run the behavioral tests
