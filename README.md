# THE GROVE — Scoring Engine

Scoring layer for THE GROVE's encrypted data pipeline for BD teams in entertainment, gaming, and live events.

## What this is

`score_target(record, icp_profile) -> dict` takes a normalized venue or company record and returns a composite conversion likelihood score across four dimensions:

- **Activity** — how active is this target in the market right now
- **Momentum** — has activity accelerated recently (with credibility weighting for emerging market venues)
- **Profile Fit** — how well does this target match the operator's ICP
- **Competition** — how contested is this opportunity (inverted: low competition scores high)

Output includes individual dimension scores, composite score, confidence level, a BD-facing rationale paragraph, and a raw signals block for audit traceability.

## Architecture

This module is intentionally stateless. It has no database connection, no external API calls, and no dependencies beyond the Python standard library. It receives normalized records from Layer 1 (ingestion) and hands scored output to Layer 3 (ranking).

Stateless design means the scoring logic is independently testable and replaceable without touching data infrastructure. When the model improves, we swap the module. We do not touch the pipeline.

## Key design decisions

- **Auditable formulas only** — no ML, every score is fully explainable. Required by enterprise pilot procurement conversations.
- **Momentum credibility weighting** — continuous soft weight rather than hard threshold, preserving signal for emerging market venues in secondary and tertiary markets.
- **Trap case rationale** — when a target scores high on activity but high on competition risk, the rationale leads with risk rather than opportunity. Prevents BD leads from anchoring on the wrong signal.
- **Data provenance cap** — confidence float and label are capped together when data_sources is empty, preventing silent inconsistency between orchestration filter and rationale output.

## Tests

67 tests across 9 classes. Zero external dependencies.

```
python3 -m pytest test_scoring_engine.py
```

## Pipeline context

| Layer | Component | Status |
|-------|-----------|--------|
| 1 | Ingestion | In progress |
| 2 | Scoring | Complete |
| 3 | Ranking | Planned |
| 4 | Generation | Planned |
| 5 | CRM Delivery | Planned |

---

Built by Maya Cohen, Founder & CEO, THE GROVE. Los Angeles, CA.
