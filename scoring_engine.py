"""
THE GROVE — Scoring Engine (Layer 2)
Entry point: score_target(record, icp_profile) -> dict

PIPELINE ROLE
-------------
This module is the second of five layers in THE GROVE data pipeline:
ingestion → scoring → ranking → generation → CRM delivery.

Layer 1 (ingestion) normalises raw signals from sources including the
Ticketmaster Discovery API and LinkedIn into a flat venue or company record,
structuring event history in 90-day buckets. This module receives that
normalised record and an ICP profile dict supplied by the caller, and returns
a fully scored result dict that Layer 3 (ranking) consumes. The contract
between layers is the output schema: scores.composite as the primary sort key,
confidence.score as the filter gate, scorer_version for audit lineage, and the
signals block for dimension-level traceability.

STATELESS DESIGN
----------------
score_target() is a pure function. It holds no database connections, no
in-memory state, and no external I/O. The same inputs always produce the same
outputs. This was a deliberate architectural choice: the scoring logic must be
independently testable and replaceable without touching any data infrastructure.
When closed-deal data from pilots accumulates to the point where an ML-based
scoring layer becomes viable, it can be introduced by swapping this module's
internals behind the same function signature without disrupting the ingestion
layer above or the ranking layer below.

MOMENTUM CREDIBILITY WEIGHTING
-------------------------------
The momentum score uses a continuous credibility weight that scales the growth
rate signal based on absolute event volume (MOMENTUM_CREDIBILITY_FLOOR to
MOMENTUM_CREDIBILITY_CEILING events per 90 days). A venue growing 100% from
2 to 4 events scores meaningfully lower than a venue growing 47% from 15 to
22 events.

A hard threshold approach was considered and rejected. The target market
includes secondary and tertiary venues, regional promoters, and emerging
festival operators — accounts doing 3 to 8 events per 90 days that are
actively growing. This segment represents a core conversion opportunity for
pilot customers and is systematically ignored by competing tools. A hard
threshold would produce a cliff edge that discounts this entire segment; the
continuous weight applies a proportional, auditable discount that preserves
signal without misrepresenting small-sample growth rates as equivalent to
large-scale growth.

The floor, ceiling, and minimum weight are module-level constants
(MOMENTUM_CREDIBILITY_FLOOR, MOMENTUM_CREDIBILITY_CEILING,
MOMENTUM_CREDIBILITY_MIN_WEIGHT) and should be tuned as closed-deal data
from pilots accumulates.

TRAP CASE RATIONALE ORDERING
-----------------------------
When a target scores above TRAP_COMPOSITE_MIN on composite, above
TRAP_ACTIVITY_MIN on activity, and carries a meaningful competition signal
(active RFP, or an incumbent vendor with more than TRAP_COMPETITOR_COUNT_MIN
known competitors), the rationale paragraph leads with the competition risk
rather than the activity headline.

This ordering is not cosmetic. In user testing, BD leads anchored on the first
signal they read. A rationale that opens with "strong market activity, 72%
acceleration" and closes with "active RFP with incumbent vendor" trains leads
to treat the competition warning as a footnote on an otherwise attractive
account. The trap case is specifically the scenario where high activity is the
reason the opportunity is heavily contested, not evidence that it is undefended.
Leading with risk reframes the account correctly before the lead reads any
activity data.

DATA PROVENANCE AND CONFIDENCE CAPPING
---------------------------------------
confidence.score (float, 0–1) and confidence.label (low / medium / high) are
always capped together when data_sources is an explicitly empty list. Capping
only the label while leaving the float at its computed value would create a
silent inconsistency: the orchestration layer uses the float to filter records
into downstream processing, while the rationale generator uses the label to
qualify its language. A record with score=0.95 and label="low" would pass
the orchestration filter while the rationale simultaneously flagged the data
as untrustworthy. That split would be invisible in production and difficult
to trace. Capping both values at the low threshold when provenance is absent
keeps the contract between the scoring layer and its callers coherent.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

SCORER_VERSION = "1.0.0"

# Trap case detection thresholds — tune as pilot data accumulates.
# When all conditions are met the rationale leads with risk, not opportunity.
TRAP_COMPOSITE_MIN: float = 55.0       # composite must exceed this
TRAP_ACTIVITY_MIN: float = 70.0        # activity must exceed this
TRAP_COMPETITOR_COUNT_MIN: int = 2     # competitor count that triggers when incumbent is also present

# Momentum credibility constants — tune as pilot data accumulates.
# Growth rate is weighted at MOMENTUM_CREDIBILITY_MIN_WEIGHT at or below the floor,
# 1.0 at or above the ceiling, and interpolated linearly between the two.
MOMENTUM_CREDIBILITY_FLOOR: int = 5      # events per 90d
MOMENTUM_CREDIBILITY_CEILING: int = 15   # events per 90d
MOMENTUM_CREDIBILITY_MIN_WEIGHT: float = 0.50

# Composite dimension weights — must sum to 1.0
_DIMENSION_WEIGHTS: dict[str, float] = {
    "activity": 0.30,
    "momentum": 0.25,
    "profile_fit": 0.25,
    "competition": 0.20,
}

# Confidence field weights — must sum to 1.0.
# Critical signals (events_last_90d, relationship_depth) are highest.
# Supporting signals (announcements, job_postings) are half that weight.
# Nice-to-have fields (tech_stack, annual_revenue_usd) are low.
_CONFIDENCE_WEIGHTS: dict[str, float] = {
    "events_last_90d": 0.20,
    "relationship_depth": 0.20,
    "announcements_last_30d": 0.10,
    "job_postings_active": 0.10,
    "events_prior_90d": 0.10,
    "last_active_date": 0.08,
    "known_competitors_present": 0.05,
    "rfp_active": 0.05,
    "vertical": 0.04,
    "geography": 0.04,
    "tech_stack": 0.02,
    "annual_revenue_usd": 0.02,
}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def score_target(record: dict, icp_profile: dict) -> dict:
    """
    Score a normalized venue or company record against an ICP profile.

    Args:
        record: Normalized target record from the ingestion layer.
        icp_profile: Flat dict describing the ideal customer profile for this
            pilot/client. Required keys: target_verticals, geography_preferences,
            preferred_employee_count_range, preferred_deal_size_range,
            relationship_depth_minimum.

    Returns:
        Dict containing scorer_version, scored_at, per-dimension scores,
        composite score, confidence, rationale, and raw signals.
    """
    activity_score, activity_signals = _score_activity(record)
    momentum_score, momentum_signals = _score_momentum(record)
    profile_fit_score, profile_fit_signals = _score_profile_fit(record, icp_profile)
    competition_score, competition_signals = _score_competition(record)

    composite = round(
        activity_score * _DIMENSION_WEIGHTS["activity"]
        + momentum_score * _DIMENSION_WEIGHTS["momentum"]
        + profile_fit_score * _DIMENSION_WEIGHTS["profile_fit"]
        + competition_score * _DIMENSION_WEIGHTS["competition"],
        2,
    )

    confidence_float, confidence_label = _compute_confidence(record)

    scores: dict[str, float] = {
        "activity": activity_score,
        "momentum": momentum_score,
        "profile_fit": profile_fit_score,
        "competition": competition_score,
        "composite": composite,
    }

    return {
        "id": record.get("id"),
        "scorer_version": SCORER_VERSION,
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "scores": scores,
        "confidence": {
            "score": confidence_float,
            "label": confidence_label,
        },
        "rationale": _generate_rationale(record, scores, confidence_label),
        "signals": {
            "activity": activity_signals,
            "momentum": momentum_signals,
            "profile_fit": profile_fit_signals,
            "competition": competition_signals,
        },
    }


# ---------------------------------------------------------------------------
# Dimension scorers
# ---------------------------------------------------------------------------

def _score_activity(record: dict) -> tuple[float, dict]:
    """
    How active is this target in the market right now?

    Weights within this dimension:
      events_last_90d       50%  — primary market-presence signal
      announcements_last_30d 25%  — press / deal buzz
      job_postings_active   15%  — organisational expansion proxy
      last_active_date      10%  — recency decay
    """
    signals: dict[str, Any] = {}

    # Events (ceiling at 10 → 100)
    events = record.get("events_last_90d")
    if events is not None:
        event_score = min(100.0, float(events) * 10.0)
        signals["events_last_90d"] = events
    else:
        event_score = 0.0

    # Announcements (ceiling at 5 → 100)
    announcements = record.get("announcements_last_30d")
    if announcements is not None:
        announcement_score = min(100.0, float(announcements) * 20.0)
        signals["announcements_last_30d"] = announcements
    else:
        announcement_score = 0.0

    # Job postings (ceiling at 10 → 100)
    job_postings = record.get("job_postings_active")
    if job_postings is not None:
        job_score = min(100.0, float(job_postings) * 10.0)
        signals["job_postings_active"] = job_postings
    else:
        job_score = 0.0

    # Recency decay from last_active_date
    last_active_str = record.get("last_active_date")
    if last_active_str:
        days_since = _days_since_iso(last_active_str)
        if days_since <= 30:
            recency_score = 100.0
        elif days_since <= 90:
            # Linear decay: 100 → 50 over days 30–90
            recency_score = 100.0 - ((days_since - 30) / 60.0) * 50.0
        elif days_since <= 180:
            # Linear decay: 50 → 20 over days 90–180
            recency_score = 50.0 - ((days_since - 90) / 90.0) * 30.0
        else:
            # Linear decay: 20 → 0 over days 180–360
            recency_score = max(0.0, 20.0 - ((days_since - 180) / 180.0) * 20.0)
        signals["days_since_last_active"] = days_since
    else:
        recency_score = 0.0

    activity = (
        event_score * 0.50
        + announcement_score * 0.25
        + job_score * 0.15
        + recency_score * 0.10
    )
    return round(activity, 2), signals


def _score_momentum(record: dict) -> tuple[float, dict]:
    """
    Has activity accelerated recently?

    Primary: event growth rate, credibility-weighted by absolute event volume — 70%
    Supporting: announcements (buzz proxy) — 20%
    Supporting: job postings (expansion proxy) — 10%

    Growth mapping:  -100% → 0,  0% → 50,  +100% → 100  (linear, clamped)

    The growth score is multiplied by a credibility weight that scales from
    MOMENTUM_CREDIBILITY_MIN_WEIGHT at MOMENTUM_CREDIBILITY_FLOOR events to 1.0
    at MOMENTUM_CREDIBILITY_CEILING events. This prevents a small-sample growth
    rate (e.g. 2 → 4 events) from outscoring a high-volume growth rate (15 → 22).
    """
    signals: dict[str, Any] = {}

    current = record.get("events_last_90d")
    prior = record.get("events_prior_90d")
    signals["events_last_90d"] = current
    signals["events_prior_90d"] = prior

    if current is None or prior is None:
        growth_score = 50.0  # insufficient data — neutral
        signals["growth_rate"] = None
    elif prior == 0 and current == 0:
        growth_score = 50.0
        signals["growth_rate"] = 0.0
    elif prior == 0 and current > 0:
        # Re-entry or new activity from a dormant baseline — strong positive
        growth_score = 90.0
        signals["growth_rate"] = None  # undefined from zero
        signals["new_activity_from_zero"] = True
    else:
        growth_rate = (current - prior) / float(prior)
        growth_score = max(0.0, min(100.0, 50.0 + growth_rate * 50.0))
        signals["growth_rate"] = round(growth_rate, 3)

    credibility = _momentum_credibility_weight(current)
    effective_growth_score = growth_score * credibility
    signals["credibility_weight"] = round(credibility, 3)

    announcements = record.get("announcements_last_30d")
    buzz_score = min(100.0, float(announcements) * 20.0) if announcements is not None else 50.0

    job_postings = record.get("job_postings_active")
    expansion_score = min(100.0, float(job_postings) * 10.0) if job_postings is not None else 50.0

    momentum = (
        effective_growth_score * 0.70
        + buzz_score * 0.20
        + expansion_score * 0.10
    )
    return round(momentum, 2), signals


def _momentum_credibility_weight(events: int | None) -> float:
    """
    Continuous credibility scalar for the growth rate signal.

    Returns MOMENTUM_CREDIBILITY_MIN_WEIGHT at or below MOMENTUM_CREDIBILITY_FLOOR,
    1.0 at or above MOMENTUM_CREDIBILITY_CEILING, and interpolates linearly between.
    """
    if events is None or events <= MOMENTUM_CREDIBILITY_FLOOR:
        return MOMENTUM_CREDIBILITY_MIN_WEIGHT
    if events >= MOMENTUM_CREDIBILITY_CEILING:
        return 1.0
    span = MOMENTUM_CREDIBILITY_CEILING - MOMENTUM_CREDIBILITY_FLOOR
    position = (events - MOMENTUM_CREDIBILITY_FLOOR) / span
    return MOMENTUM_CREDIBILITY_MIN_WEIGHT + position * (1.0 - MOMENTUM_CREDIBILITY_MIN_WEIGHT)


def _score_profile_fit(record: dict, icp: dict) -> tuple[float, dict]:
    """
    How well does this target match the caller's ICP?

    Sub-dimensions and weights (normalised over present components):
      vertical match              30%
      geography match             20%
      employee count proximity    20%
      deal size proximity         20%
      relationship depth          10%
    """
    signals: dict[str, Any] = {}
    component_scores: list[float] = []
    component_weights: list[float] = []

    # Vertical match
    record_vertical = record.get("vertical")
    target_verticals = icp.get("target_verticals", [])
    if record_vertical and target_verticals:
        match = record_vertical in target_verticals
        component_scores.append(100.0 if match else 0.0)
        component_weights.append(0.30)
        signals["vertical_match"] = match

    # Geography match
    record_geo = record.get("geography")
    geo_prefs = icp.get("geography_preferences", [])
    if record_geo and geo_prefs:
        match = record_geo in geo_prefs
        component_scores.append(100.0 if match else 0.0)
        component_weights.append(0.20)
        signals["geography_match"] = match

    # Employee count proximity
    employee_count = record.get("employee_count")
    emp_range = icp.get("preferred_employee_count_range")
    if employee_count is not None and emp_range and len(emp_range) == 2:
        emp_score = _range_proximity_score(employee_count, emp_range[0], emp_range[1])
        component_scores.append(emp_score)
        component_weights.append(0.20)
        signals["employee_count_fit"] = round(emp_score, 2)

    # Deal size proximity
    deal_size = record.get("deal_size_avg_usd")
    deal_range = icp.get("preferred_deal_size_range")
    if deal_size is not None and deal_range and len(deal_range) == 2:
        deal_score = _range_proximity_score(deal_size, deal_range[0], deal_range[1])
        component_scores.append(deal_score)
        component_weights.append(0.20)
        signals["deal_size_fit"] = round(deal_score, 2)

    # Relationship depth
    rel_depth = record.get("relationship_depth") or 0
    rel_min = icp.get("relationship_depth_minimum", 0)
    if rel_depth >= rel_min:
        rel_score = 100.0
    else:
        # Partial credit proportional to how close they are to the minimum
        rel_score = (rel_depth / max(rel_min, 1)) * 70.0
    component_scores.append(rel_score)
    component_weights.append(0.10)
    signals["relationship_depth"] = rel_depth
    signals["relationship_depth_minimum"] = rel_min

    if not component_scores:
        return 50.0, signals

    total_weight = sum(component_weights)
    weighted_sum = sum(s * w for s, w in zip(component_scores, component_weights))
    profile_fit = weighted_sum / total_weight
    return round(profile_fit, 2), signals


def _score_competition(record: dict) -> tuple[float, dict]:
    """
    How contested is this opportunity? Inverted: low competition → high score.

    Raw competition components:
      known_competitors_present  up to 60 pts (12 pts each, ceiling 5)
      incumbent_vendor present   25 pts
      rfp_active                 hard 15-pt penalty (applied before inversion)

    Final score = 100 − raw_competition
    """
    signals: dict[str, Any] = {}

    competitors = record.get("known_competitors_present") or 0
    competitor_raw = min(60.0, float(competitors) * 12.0)
    signals["known_competitors_present"] = competitors

    incumbent = record.get("incumbent_vendor")
    incumbent_raw = 25.0 if incumbent else 0.0
    signals["incumbent_vendor"] = bool(incumbent)
    if incumbent:
        signals["incumbent_name"] = incumbent

    rfp_active = record.get("rfp_active") or False
    rfp_penalty = 15.0 if rfp_active else 0.0
    signals["rfp_active"] = rfp_active

    raw_competition = min(100.0, competitor_raw + incumbent_raw + rfp_penalty)
    signals["raw_competition_score"] = round(raw_competition, 2)

    competition_score = 100.0 - raw_competition
    return round(competition_score, 2), signals


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------

def _compute_confidence(record: dict) -> tuple[float, str]:
    """
    Confidence is the weighted fraction of critical fields present in the record.
    0.0–1.0 float plus a categorical label (low / medium / high).

    An explicitly empty data_sources list is treated as a provenance failure:
    field values may be present but their origin is unknown, so both the float
    and the label are capped at low regardless of field completeness.
    """
    earned = sum(
        weight
        for field, weight in _CONFIDENCE_WEIGHTS.items()
        if _field_is_present(record.get(field))
    )
    score = round(earned, 3)

    data_sources = record.get("data_sources")
    if isinstance(data_sources, list) and len(data_sources) == 0:
        return min(score, 0.444), "low"

    if score >= 0.75:
        label = "high"
    elif score >= 0.45:
        label = "medium"
    else:
        label = "low"
    return score, label


# ---------------------------------------------------------------------------
# Rationale generation
# ---------------------------------------------------------------------------

def _generate_rationale(record: dict, scores: dict, confidence_label: str) -> str:
    """Build a one-paragraph human-readable rationale for a BD lead."""
    name = record.get("name") or "This target"
    composite = scores["composite"]
    activity = scores["activity"]
    momentum = scores["momentum"]
    profile_fit = scores["profile_fit"]

    rfp_active = record.get("rfp_active") or False
    incumbent = record.get("incumbent_vendor")
    competitors = record.get("known_competitors_present") or 0

    if _is_trap_case(composite, activity, rfp_active, competitors, incumbent):
        return _rationale_trap_case(name, composite, activity, momentum, profile_fit,
                                    rfp_active, incumbent, competitors, confidence_label, record)

    return _rationale_standard(name, composite, activity, momentum, profile_fit,
                               rfp_active, incumbent, confidence_label, record)


def _is_trap_case(
    composite: float,
    activity: float,
    rfp_active: bool,
    competitors: int,
    incumbent: str | None,
) -> bool:
    """
    High-activity target with meaningful conversion risk.
    Triggers risk-first rationale ordering to prevent BD leads from anchoring
    on activity signals before registering competition constraints.
    """
    if composite <= TRAP_COMPOSITE_MIN or activity <= TRAP_ACTIVITY_MIN:
        return False
    return rfp_active or (competitors > TRAP_COMPETITOR_COUNT_MIN and incumbent is not None)


def _rationale_trap_case(
    name: str,
    composite: float,
    activity: float,
    momentum: float,
    profile_fit: float,
    rfp_active: bool,
    incumbent: str | None,
    competitors: int,
    confidence_label: str,
    record: dict,
) -> str:
    """Risk-first rationale for high-activity targets with significant conversion barriers."""

    # Lead with risk
    if rfp_active and incumbent:
        risk_clause = (
            f"{name} presents a high-activity target with significant conversion risk. "
            f"An active RFP with {incumbent} as the incumbent vendor substantially increases "
            f"acquisition cost and constrains positioning flexibility. "
            f"Proceed only if you have an existing relationship or a specific differentiator for this account."
        )
    elif rfp_active:
        risk_clause = (
            f"{name} presents a high-activity target with significant conversion risk. "
            f"An active RFP is in progress, substantially increasing acquisition cost and "
            f"constraining positioning flexibility. "
            f"Proceed only if you have an existing relationship or a specific differentiator for this account."
        )
    else:
        # Elevated competitor count + incumbent, no RFP
        risk_clause = (
            f"{name} presents a high-activity target with meaningful displacement risk. "
            f"{incumbent} is the incumbent vendor with {competitors} known competitors in the field. "
            f"Proceed only if you have an existing relationship or a compelling differentiator."
        )

    # Activity and momentum as supporting context, not the lead
    events = record.get("events_last_90d") or 0
    current = record.get("events_last_90d")
    prior = record.get("events_prior_90d")

    if activity >= 70:
        activity_context = f"The underlying activity signal is strong ({events} events in the last 90 days"
        if momentum >= 70 and current is not None and prior is not None and prior > 0:
            growth_pct = round((current - prior) / prior * 100)
            activity_context += f", up {growth_pct}% from the prior period"
        activity_context += "), which is what makes this account attractive to multiple vendors simultaneously."
    else:
        activity_context = (
            f"The account shows {events} events in the last 90 days — "
            "visible enough to attract competitive interest."
        )

    # Profile fit
    if profile_fit >= 75:
        fit_clause = "It aligns with your ICP on vertical and geography."
    elif profile_fit >= 50:
        fit_clause = "ICP alignment is partial — confirm vertical and size fit before committing resources."
    else:
        fit_clause = "ICP alignment is weak, compounding the conversion risk."

    # Composite framing — explain the score rather than lead with it
    composite_clause = (
        f"The composite score of {round(composite, 1)} reflects the competition drag "
        f"on what would otherwise be a top-tier target."
    )

    # Confidence qualifier
    if confidence_label == "low":
        conf_clause = "Data completeness is low; validate signals before committing BD resources."
    elif confidence_label == "medium":
        conf_clause = "Confidence is moderate — a discovery call would close key data gaps."
    else:
        conf_clause = "Signal data is complete."

    return (
        f"{risk_clause} "
        f"{activity_context} "
        f"{fit_clause} "
        f"{composite_clause} "
        f"{conf_clause}"
    )


def _rationale_standard(
    name: str,
    composite: float,
    activity: float,
    momentum: float,
    profile_fit: float,
    rfp_active: bool,
    incumbent: str | None,
    confidence_label: str,
    record: dict,
) -> str:
    """Standard opportunity-first rationale for non-trap-case targets."""

    # Opening — overall priority assessment
    if composite >= 80:
        opening = f"{name} is a high-priority opportunity"
    elif composite >= 60:
        opening = f"{name} is a solid near-term opportunity"
    elif composite >= 40:
        opening = f"{name} shows moderate potential"
    else:
        opening = f"{name} is a low-priority target at this time"

    # Activity clause
    events = record.get("events_last_90d") or 0
    if activity >= 70:
        activity_clause = f"with strong market activity ({events} events in the last 90 days)"
    elif activity >= 40:
        activity_clause = f"with moderate market presence ({events} events in the last 90 days)"
    else:
        activity_clause = "with limited visible market activity"

    # Momentum clause
    current = record.get("events_last_90d")
    prior = record.get("events_prior_90d")
    if momentum >= 70 and current is not None and prior is not None:
        if prior == 0:
            momentum_clause = (
                "Activity has emerged from a previously dormant baseline, "
                "signalling a market re-entry worth engaging now."
            )
        else:
            growth_pct = round((current - prior) / prior * 100)
            direction = "accelerated" if growth_pct > 0 else "shifted"
            momentum_clause = (
                f"Activity has {direction} {abs(growth_pct)}% versus the prior 90-day period, "
                "suggesting growing organisational engagement."
            )
    elif momentum >= 50:
        momentum_clause = "Activity levels are stable with no clear acceleration or deceleration."
    else:
        momentum_clause = (
            "Activity appears to be decelerating relative to the prior period, "
            "compressing the window for timely engagement."
        )

    # Profile fit clause
    if profile_fit >= 75:
        fit_clause = "The target aligns closely with your ICP across vertical, geography, and size."
    elif profile_fit >= 50:
        fit_clause = (
            "The target is a partial ICP match — "
            "review vertical or size alignment before prioritising outreach."
        )
    else:
        fit_clause = (
            "The target shows meaningful deviation from your ICP "
            "and should be deprioritised unless a strategic exception applies."
        )

    # Competition clause
    competition = record.get("known_competitors_present") or 0
    if not rfp_active and not incumbent and competition <= 1:
        comp_clause = "The competitive landscape is light — first-mover positioning is available."
    elif not rfp_active and competition <= 2 and not incumbent:
        comp_clause = "Some competitive presence exists but the field is not crowded."
    elif rfp_active:
        incumbent_note = f" with {incumbent} as the incumbent vendor" if incumbent else ""
        comp_clause = (
            f"An active RFP is in progress{incumbent_note}, "
            "significantly increasing conversion cost and reducing positioning flexibility."
        )
    elif incumbent:
        comp_clause = (
            f"{incumbent} is the incumbent vendor; "
            "displacement will require a sharp differentiation case."
        )
    else:
        comp_clause = "Competitive pressure is elevated — approach with a clear differentiation narrative."

    # Confidence qualifier
    if confidence_label == "low":
        conf_clause = "Data completeness is low; validate key signals before committing BD resources."
    elif confidence_label == "medium":
        conf_clause = "Confidence is moderate — a discovery call would close key data gaps."
    else:
        conf_clause = "Signal coverage is sufficient to act on this score with confidence."

    return (
        f"{opening} {activity_clause}. "
        f"{momentum_clause} "
        f"{fit_clause} "
        f"{comp_clause} "
        f"{conf_clause}"
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _range_proximity_score(value: float, low: float, high: float) -> float:
    """
    100 when value is inside [low, high].
    Decays linearly to 0 at a distance of one full range-width outside the boundary.
    """
    if low <= value <= high:
        return 100.0
    range_width = max(float(high - low), 1.0)
    distance = float(low - value) if value < low else float(value - high)
    return max(0.0, 100.0 * (1.0 - distance / range_width))


def _days_since_iso(iso_date: str) -> int:
    """Return calendar days between an ISO 8601 date/datetime string and today."""
    today = date.today()
    try:
        # Handle full datetime strings and bare date strings
        parsed = datetime.fromisoformat(iso_date.replace("Z", "+00:00"))
        target = parsed.date()
    except ValueError:
        target = date.fromisoformat(iso_date[:10])
    return max(0, (today - target).days)


def _field_is_present(value: Any) -> bool:
    """A field counts as present when it carries meaningful data (not None or empty)."""
    if value is None:
        return False
    if isinstance(value, str):
        return len(value.strip()) > 0
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True  # int, float, bool — present when not None
