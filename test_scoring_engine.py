"""
Tests for THE GROVE scoring engine.

Run with:  python -m pytest test_scoring_engine.py -v
"""

from __future__ import annotations

import pytest
from scoring_engine import (
    MOMENTUM_CREDIBILITY_CEILING,
    MOMENTUM_CREDIBILITY_FLOOR,
    MOMENTUM_CREDIBILITY_MIN_WEIGHT,
    SCORER_VERSION,
    _compute_confidence,
    _momentum_credibility_weight,
    _range_proximity_score,
    _score_activity,
    _score_competition,
    _score_momentum,
    _score_profile_fit,
    score_target,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

FULL_RECORD: dict = {
    "id": "venue-001",
    "name": "Meridian Arena",
    "type": "venue",
    "vertical": "live_events",
    "geography": "US-CA",
    "employee_count": 250,
    "annual_revenue_usd": 12_000_000.0,
    "events_last_90d": 8,
    "events_prior_90d": 4,
    "announcements_last_30d": 3,
    "job_postings_active": 5,
    "last_active_date": "2026-04-10",
    "deal_size_avg_usd": 150_000.0,
    "tech_stack": ["Ticketmaster", "HubSpot"],
    "existing_customer": False,
    "relationship_depth": 2,
    "known_competitors_present": 1,
    "incumbent_vendor": None,
    "rfp_active": False,
    "data_sources": ["ticketmaster", "linkedin"],
    "record_created_at": "2026-01-01T00:00:00Z",
    "record_updated_at": "2026-04-15T00:00:00Z",
}

GAMING_ICP: dict = {
    "target_verticals": ["gaming", "esports"],
    "geography_preferences": ["US-CA", "US-WA"],
    "preferred_employee_count_range": [100, 500],
    "preferred_deal_size_range": [50_000, 300_000],
    "relationship_depth_minimum": 1,
}

LIVE_EVENTS_ICP: dict = {
    "target_verticals": ["live_events", "entertainment"],
    "geography_preferences": ["US-CA", "US-NY", "US-TX"],
    "preferred_employee_count_range": [100, 1000],
    "preferred_deal_size_range": [75_000, 500_000],
    "relationship_depth_minimum": 1,
}


# ---------------------------------------------------------------------------
# Output contract
# ---------------------------------------------------------------------------

class TestOutputContract:
    def test_top_level_keys_present(self):
        result = score_target(FULL_RECORD, LIVE_EVENTS_ICP)
        for key in ("id", "scorer_version", "scored_at", "scores", "confidence", "rationale", "signals"):
            assert key in result, f"Missing top-level key: {key}"

    def test_scorer_version(self):
        result = score_target(FULL_RECORD, LIVE_EVENTS_ICP)
        assert result["scorer_version"] == SCORER_VERSION == "1.0.0"

    def test_score_keys_present(self):
        result = score_target(FULL_RECORD, LIVE_EVENTS_ICP)
        for dim in ("activity", "momentum", "profile_fit", "competition", "composite"):
            assert dim in result["scores"], f"Missing score dimension: {dim}"

    def test_confidence_keys_present(self):
        result = score_target(FULL_RECORD, LIVE_EVENTS_ICP)
        assert "score" in result["confidence"]
        assert "label" in result["confidence"]

    def test_id_passthrough(self):
        result = score_target(FULL_RECORD, LIVE_EVENTS_ICP)
        assert result["id"] == "venue-001"

    def test_rationale_is_non_empty_string(self):
        result = score_target(FULL_RECORD, LIVE_EVENTS_ICP)
        assert isinstance(result["rationale"], str)
        assert len(result["rationale"]) > 50


# ---------------------------------------------------------------------------
# Score bounds
# ---------------------------------------------------------------------------

class TestScoreBounds:
    def _all_scores_in_range(self, record, icp):
        result = score_target(record, icp)
        for dim, val in result["scores"].items():
            assert 0.0 <= val <= 100.0, f"{dim} score {val} out of bounds"

    def test_bounds_full_record(self):
        self._all_scores_in_range(FULL_RECORD, LIVE_EVENTS_ICP)

    def test_bounds_sparse_record(self):
        sparse = {"id": "x", "name": "Sparse Co"}
        self._all_scores_in_range(sparse, LIVE_EVENTS_ICP)

    def test_bounds_maxed_signals(self):
        maxed = {**FULL_RECORD, "events_last_90d": 999, "announcements_last_30d": 999, "job_postings_active": 999}
        self._all_scores_in_range(maxed, LIVE_EVENTS_ICP)

    def test_confidence_score_between_zero_and_one(self):
        result = score_target(FULL_RECORD, LIVE_EVENTS_ICP)
        assert 0.0 <= result["confidence"]["score"] <= 1.0

    def test_confidence_label_valid(self):
        result = score_target(FULL_RECORD, LIVE_EVENTS_ICP)
        assert result["confidence"]["label"] in ("low", "medium", "high")


# ---------------------------------------------------------------------------
# Composite weight arithmetic
# ---------------------------------------------------------------------------

class TestCompositeWeighting:
    def test_composite_matches_manual_calculation(self):
        result = score_target(FULL_RECORD, LIVE_EVENTS_ICP)
        s = result["scores"]
        expected = round(
            s["activity"] * 0.30
            + s["momentum"] * 0.25
            + s["profile_fit"] * 0.25
            + s["competition"] * 0.20,
            2,
        )
        assert result["scores"]["composite"] == expected


# ---------------------------------------------------------------------------
# Activity scoring
# ---------------------------------------------------------------------------

class TestActivityScoring:
    def test_zero_events_reduces_activity(self):
        low = {**FULL_RECORD, "events_last_90d": 0, "announcements_last_30d": 0, "job_postings_active": 0}
        score, _ = _score_activity(low)
        assert score < 30.0

    def test_high_events_raises_activity(self):
        high = {**FULL_RECORD, "events_last_90d": 10}
        score, _ = _score_activity(high)
        assert score >= 60.0

    def test_events_capped_at_100(self):
        capped = {**FULL_RECORD, "events_last_90d": 999, "announcements_last_30d": 999,
                  "job_postings_active": 999, "last_active_date": "2026-04-24"}
        score, _ = _score_activity(capped)
        assert score == 100.0

    def test_missing_events_field_does_not_crash(self):
        no_events = {k: v for k, v in FULL_RECORD.items() if k != "events_last_90d"}
        score, _ = _score_activity(no_events)
        assert 0.0 <= score <= 100.0

    def test_recent_activity_date_scores_higher_than_stale(self):
        recent = {**FULL_RECORD, "last_active_date": "2026-04-20", "events_last_90d": 0,
                  "announcements_last_30d": 0, "job_postings_active": 0}
        stale = {**FULL_RECORD, "last_active_date": "2024-01-01", "events_last_90d": 0,
                 "announcements_last_30d": 0, "job_postings_active": 0}
        recent_score, _ = _score_activity(recent)
        stale_score, _ = _score_activity(stale)
        assert recent_score > stale_score


# ---------------------------------------------------------------------------
# Momentum scoring
# ---------------------------------------------------------------------------

class TestMomentumScoring:
    def test_positive_growth_scores_above_50(self):
        growing = {**FULL_RECORD, "events_last_90d": 8, "events_prior_90d": 4}
        score, signals = _score_momentum(growing)
        assert score > 50.0
        assert signals["growth_rate"] == pytest.approx(1.0)

    def test_negative_growth_scores_below_50(self):
        declining = {**FULL_RECORD, "events_last_90d": 2, "events_prior_90d": 8}
        score, signals = _score_momentum(declining)
        assert score < 50.0
        assert signals["growth_rate"] < 0

    def test_flat_growth_at_scale_scores_near_50(self):
        # At full credibility (above ceiling), flat growth yields a neutral score.
        flat = {**FULL_RECORD, "events_last_90d": 20, "events_prior_90d": 20}
        score, signals = _score_momentum(flat)
        assert signals["growth_rate"] == pytest.approx(0.0)
        assert signals["credibility_weight"] == pytest.approx(1.0)
        assert 40.0 <= score <= 65.0

    def test_flat_growth_at_low_volume_scores_below_neutral(self):
        # At the credibility floor, the growth score is discounted below neutral.
        flat = {**FULL_RECORD, "events_last_90d": 5, "events_prior_90d": 5}
        score, signals = _score_momentum(flat)
        assert signals["growth_rate"] == pytest.approx(0.0)
        assert signals["credibility_weight"] == pytest.approx(MOMENTUM_CREDIBILITY_MIN_WEIGHT)
        assert score < 50.0

    def test_emergence_from_zero_credibility_discounted(self):
        # New activity from zero is a strong signal (growth_score=90) but still
        # subject to credibility discount at low absolute volume.
        emerging = {**FULL_RECORD, "events_last_90d": 5, "events_prior_90d": 0}
        score, signals = _score_momentum(emerging)
        assert signals.get("new_activity_from_zero") is True
        assert signals["credibility_weight"] == pytest.approx(MOMENTUM_CREDIBILITY_MIN_WEIGHT)
        # Score should be positive but discounted from the raw 90-point growth signal.
        assert 40.0 <= score <= 70.0

    def test_both_zero_scores_neutral(self):
        dormant = {**FULL_RECORD, "events_last_90d": 0, "events_prior_90d": 0}
        score, _ = _score_momentum(dormant)
        assert 30.0 <= score <= 60.0

    def test_missing_prior_returns_neutral_growth(self):
        no_prior = {k: v for k, v in FULL_RECORD.items() if k != "events_prior_90d"}
        score, signals = _score_momentum(no_prior)
        assert signals["growth_rate"] is None
        assert 0.0 <= score <= 100.0


# ---------------------------------------------------------------------------
# Momentum credibility weight
# ---------------------------------------------------------------------------

class TestMomentumCredibility:
    def test_at_or_below_floor_returns_min_weight(self):
        assert _momentum_credibility_weight(MOMENTUM_CREDIBILITY_FLOOR) == pytest.approx(MOMENTUM_CREDIBILITY_MIN_WEIGHT)
        assert _momentum_credibility_weight(0) == pytest.approx(MOMENTUM_CREDIBILITY_MIN_WEIGHT)
        assert _momentum_credibility_weight(1) == pytest.approx(MOMENTUM_CREDIBILITY_MIN_WEIGHT)

    def test_none_returns_min_weight(self):
        assert _momentum_credibility_weight(None) == pytest.approx(MOMENTUM_CREDIBILITY_MIN_WEIGHT)

    def test_at_or_above_ceiling_returns_full_weight(self):
        assert _momentum_credibility_weight(MOMENTUM_CREDIBILITY_CEILING) == pytest.approx(1.0)
        assert _momentum_credibility_weight(50) == pytest.approx(1.0)

    def test_midpoint_interpolates_correctly(self):
        midpoint = (MOMENTUM_CREDIBILITY_FLOOR + MOMENTUM_CREDIBILITY_CEILING) // 2
        expected = MOMENTUM_CREDIBILITY_MIN_WEIGHT + 0.5 * (1.0 - MOMENTUM_CREDIBILITY_MIN_WEIGHT)
        assert _momentum_credibility_weight(midpoint) == pytest.approx(expected)

    def test_weight_increases_monotonically_with_event_count(self):
        weights = [_momentum_credibility_weight(n) for n in range(0, 20)]
        for i in range(len(weights) - 1):
            assert weights[i] <= weights[i + 1]

    def test_credibility_weight_appears_in_signals(self):
        _, signals = _score_momentum(FULL_RECORD)
        assert "credibility_weight" in signals
        assert 0.0 <= signals["credibility_weight"] <= 1.0

    def test_higher_volume_beats_higher_growth_rate(self):
        # The motivating scenario: 4→2 events (100% growth) should score lower
        # than 15→22 events (47% growth) because absolute volume carries credibility.
        scenario_1 = {"events_last_90d": 4, "events_prior_90d": 2}
        scenario_2 = {"events_last_90d": 22, "events_prior_90d": 15}
        score_1, _ = _score_momentum(scenario_1)
        score_2, _ = _score_momentum(scenario_2)
        assert score_2 > score_1

    def test_scenario_1_exact_score(self):
        # 4 events, 100% growth: credibility=0.50, effective_growth=50, supporting neutral
        score, signals = _score_momentum({"events_last_90d": 4, "events_prior_90d": 2})
        assert signals["growth_rate"] == pytest.approx(1.0)
        assert signals["credibility_weight"] == pytest.approx(0.50)
        assert score == pytest.approx(50.0)

    def test_scenario_2_exact_score(self):
        # 22 events, 47% growth: credibility=1.00, effective_growth=73.3, supporting neutral
        score, signals = _score_momentum({"events_last_90d": 22, "events_prior_90d": 15})
        assert signals["growth_rate"] == pytest.approx(7 / 15, rel=1e-3)
        assert signals["credibility_weight"] == pytest.approx(1.0)
        assert score == pytest.approx(66.33, rel=1e-2)


# ---------------------------------------------------------------------------
# Profile fit scoring
# ---------------------------------------------------------------------------

class TestProfileFitScoring:
    def test_perfect_icp_match_scores_high(self):
        record = {
            **FULL_RECORD,
            "vertical": "live_events",
            "geography": "US-CA",
            "employee_count": 250,
            "deal_size_avg_usd": 150_000.0,
            "relationship_depth": 2,
        }
        score, signals = _score_profile_fit(record, LIVE_EVENTS_ICP)
        assert score >= 85.0
        assert signals["vertical_match"] is True
        assert signals["geography_match"] is True

    def test_vertical_mismatch_reduces_score(self):
        wrong_vertical = {**FULL_RECORD, "vertical": "fintech"}
        score, signals = _score_profile_fit(wrong_vertical, LIVE_EVENTS_ICP)
        assert signals["vertical_match"] is False
        # Score should be notably lower than a full match
        full_score, _ = _score_profile_fit(FULL_RECORD, LIVE_EVENTS_ICP)
        assert score < full_score

    def test_geography_mismatch_reduces_score(self):
        wrong_geo = {**FULL_RECORD, "geography": "UK-LDN"}
        score, signals = _score_profile_fit(wrong_geo, LIVE_EVENTS_ICP)
        assert signals["geography_match"] is False

    def test_employee_count_inside_range_scores_100(self):
        record = {**FULL_RECORD, "employee_count": 500}
        icp = {**LIVE_EVENTS_ICP, "preferred_employee_count_range": [100, 1000]}
        score, signals = _score_profile_fit(record, icp)
        assert signals["employee_count_fit"] == pytest.approx(100.0)

    def test_employee_count_outside_range_penalised(self):
        record = {**FULL_RECORD, "employee_count": 5000}
        score_out, _ = _score_profile_fit(record, LIVE_EVENTS_ICP)
        record_in = {**FULL_RECORD, "employee_count": 500}
        score_in, _ = _score_profile_fit(record_in, LIVE_EVENTS_ICP)
        assert score_out < score_in

    def test_relationship_depth_below_minimum_partial_credit(self):
        shallow = {**FULL_RECORD, "relationship_depth": 0}
        icp = {**LIVE_EVENTS_ICP, "relationship_depth_minimum": 2}
        score, signals = _score_profile_fit(shallow, icp)
        assert 0.0 <= score <= 100.0
        assert signals["relationship_depth"] == 0

    def test_empty_icp_returns_midpoint(self):
        score, _ = _score_profile_fit(FULL_RECORD, {})
        # Only relationship_depth component fires when ICP has no lists/ranges
        assert 0.0 <= score <= 100.0

    def test_gaming_icp_does_not_match_live_events_vertical(self):
        score, signals = _score_profile_fit(FULL_RECORD, GAMING_ICP)
        assert signals["vertical_match"] is False


# ---------------------------------------------------------------------------
# Competition scoring
# ---------------------------------------------------------------------------

class TestCompetitionScoring:
    def test_no_competition_scores_100(self):
        clean = {**FULL_RECORD, "known_competitors_present": 0, "incumbent_vendor": None, "rfp_active": False}
        score, signals = _score_competition(clean)
        assert score == 100.0
        assert signals["raw_competition_score"] == 0.0

    def test_more_competitors_lowers_score(self):
        few = {**FULL_RECORD, "known_competitors_present": 1, "incumbent_vendor": None, "rfp_active": False}
        many = {**FULL_RECORD, "known_competitors_present": 5, "incumbent_vendor": None, "rfp_active": False}
        score_few, _ = _score_competition(few)
        score_many, _ = _score_competition(many)
        assert score_many < score_few

    def test_incumbent_penalises_score(self):
        no_incumbent = {**FULL_RECORD, "known_competitors_present": 0, "incumbent_vendor": None, "rfp_active": False}
        with_incumbent = {**FULL_RECORD, "known_competitors_present": 0, "incumbent_vendor": "LiveNation", "rfp_active": False}
        score_clean, _ = _score_competition(no_incumbent)
        score_incumbent, _ = _score_competition(with_incumbent)
        assert score_incumbent < score_clean
        assert score_clean - score_incumbent == pytest.approx(25.0)

    def test_rfp_applies_hard_15_point_penalty(self):
        no_rfp = {**FULL_RECORD, "known_competitors_present": 0, "incumbent_vendor": None, "rfp_active": False}
        with_rfp = {**FULL_RECORD, "known_competitors_present": 0, "incumbent_vendor": None, "rfp_active": True}
        score_no_rfp, signals_no = _score_competition(no_rfp)
        score_rfp, signals_yes = _score_competition(with_rfp)
        raw_delta = signals_yes["raw_competition_score"] - signals_no["raw_competition_score"]
        assert raw_delta == pytest.approx(15.0)
        assert score_no_rfp - score_rfp == pytest.approx(15.0)

    def test_competition_score_inverted(self):
        # Higher raw competition → lower final score
        _, signals_light = _score_competition(
            {**FULL_RECORD, "known_competitors_present": 0, "incumbent_vendor": None, "rfp_active": False}
        )
        _, signals_heavy = _score_competition(
            {**FULL_RECORD, "known_competitors_present": 5, "incumbent_vendor": "Rival", "rfp_active": True}
        )
        assert signals_heavy["raw_competition_score"] > signals_light["raw_competition_score"]

    def test_max_competition_floors_at_zero(self):
        worst = {**FULL_RECORD, "known_competitors_present": 999, "incumbent_vendor": "Goliath", "rfp_active": True}
        score, signals = _score_competition(worst)
        assert score == pytest.approx(0.0)
        assert signals["raw_competition_score"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# Confidence scoring
# ---------------------------------------------------------------------------

class TestConfidenceScoring:
    def test_full_record_yields_high_confidence(self):
        score, label = _compute_confidence(FULL_RECORD)
        assert label == "high"
        assert score >= 0.75

    def test_empty_record_yields_low_confidence(self):
        score, label = _compute_confidence({})
        assert label == "low"
        assert score == 0.0

    def test_critical_fields_dominate_confidence(self):
        # Record with only critical fields present should beat one with
        # only nice-to-have fields present
        critical_only = {
            "events_last_90d": 5,
            "relationship_depth": 2,
        }
        nice_to_have_only = {
            "tech_stack": ["Salesforce"],
            "annual_revenue_usd": 1_000_000.0,
        }
        score_critical, _ = _compute_confidence(critical_only)
        score_nice, _ = _compute_confidence(nice_to_have_only)
        assert score_critical > score_nice

    def test_zero_values_count_as_present(self):
        # 0 is a valid signal value, not missing data
        record_with_zeros = {
            "events_last_90d": 0,
            "relationship_depth": 0,
            "announcements_last_30d": 0,
            "job_postings_active": 0,
        }
        score, _ = _compute_confidence(record_with_zeros)
        assert score > 0.0

    def test_none_values_do_not_count(self):
        record_with_nones = {
            "events_last_90d": None,
            "relationship_depth": None,
        }
        score, _ = _compute_confidence(record_with_nones)
        assert score == 0.0

    def test_medium_confidence_band(self):
        partial = {
            "events_last_90d": 3,
            "relationship_depth": 1,
            "announcements_last_30d": 2,
        }
        score, label = _compute_confidence(partial)
        assert 0.45 <= score < 0.75
        assert label == "medium"


# ---------------------------------------------------------------------------
# Range proximity helper
# ---------------------------------------------------------------------------

class TestRangeProximityScore:
    def test_inside_range_is_100(self):
        assert _range_proximity_score(500, 100, 1000) == 100.0

    def test_at_boundary_is_100(self):
        assert _range_proximity_score(100, 100, 1000) == 100.0
        assert _range_proximity_score(1000, 100, 1000) == 100.0

    def test_at_one_range_width_below_is_zero(self):
        # range = 100–1000, width = 900, one width below low = 100 - 900 = -800
        assert _range_proximity_score(-800, 100, 1000) == pytest.approx(0.0)

    def test_at_one_range_width_above_is_zero(self):
        # one width above high = 1000 + 900 = 1900
        assert _range_proximity_score(1900, 100, 1000) == pytest.approx(0.0)

    def test_halfway_outside_is_50(self):
        # range = 0–100, width = 100, value = 150 (50 outside = half a width)
        assert _range_proximity_score(150, 0, 100) == pytest.approx(50.0)

    def test_score_decreases_as_distance_grows(self):
        scores = [_range_proximity_score(v, 100, 500) for v in [600, 700, 800]]
        assert scores[0] > scores[1] > scores[2]


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Degraded input from ingestion layer
# ---------------------------------------------------------------------------

class TestDegradedInput:
    def test_missing_firmographic_fields_returns_valid_score(self):
        # Ticketmaster gives strong event history but weak firmographic data.
        # A record with no deal_size, employee_count, or tech_stack must not
        # KeyError and must not produce a high-confidence result.
        record = {
            "id": "venue-sparse",
            "name": "Sparse Venue",
            "vertical": "live_events",
            "geography": "US-CA",
            "events_last_90d": 12,
            "events_prior_90d": 8,
            "known_competitors_present": 1,
            "rfp_active": False,
            # Deliberately absent: deal_size_avg_usd, employee_count, tech_stack,
            # relationship_depth, announcements_last_30d, job_postings_active,
            # incumbent_vendor, last_active_date, annual_revenue_usd
        }
        icp = {
            "target_verticals": ["live_events"],
            "geography_preferences": ["US-CA"],
            "preferred_employee_count_range": [50, 500],
            "preferred_deal_size_range": [50_000, 250_000],
            "relationship_depth_minimum": 1,
        }
        result = score_target(record, icp)
        for dim in ("activity", "momentum", "profile_fit", "competition", "composite"):
            assert 0.0 <= result["scores"][dim] <= 100.0, f"{dim} out of bounds"
        assert result["confidence"]["label"] in ("low", "medium"), (
            "Sparse firmographic data should not yield high confidence"
        )

    def test_both_periods_zero_no_division_error(self):
        # Venue that has gone dark: zero events in both the current and prior
        # 90-day windows. Must not raise ZeroDivisionError. Both activity and
        # momentum should score low — this is not a neutral or unknown signal,
        # it is confirmed inactivity.
        record = {
            "id": "venue-dark",
            "name": "Dark Venue",
            "events_last_90d": 0,
            "events_prior_90d": 0,
        }
        result = score_target(record, {})
        assert 0.0 <= result["scores"]["activity"] <= 100.0
        assert 0.0 <= result["scores"]["momentum"] <= 100.0
        assert result["scores"]["activity"] < 40.0, (
            "Zero events should produce a low activity score"
        )
        assert result["scores"]["momentum"] < 50.0, (
            "Zero events in both periods should produce a below-neutral momentum score"
        )

    def test_empty_data_sources_does_not_yield_high_confidence(self):
        # A fully-populated record where data_sources is an empty list means
        # field values are present but their provenance is unknown — they are
        # unverified. Confidence must not be high regardless of field completeness.
        record = {**FULL_RECORD, "data_sources": []}
        result = score_target(record, LIVE_EVENTS_ICP)
        assert result["confidence"]["label"] != "high", (
            "Empty data_sources means unverified fields — confidence must not be high"
        )


# ---------------------------------------------------------------------------
# End-to-end scenarios
# ---------------------------------------------------------------------------

class TestEndToEndScenarios:
    def test_hot_deal_scores_high_composite(self):
        """Active, growing, ICP-matched, no competition → should score 70+."""
        hot = {
            "id": "hot-001",
            "name": "Summit Live",
            "vertical": "live_events",
            "geography": "US-CA",
            "employee_count": 300,
            "events_last_90d": 9,
            "events_prior_90d": 4,
            "announcements_last_30d": 4,
            "job_postings_active": 6,
            "last_active_date": "2026-04-22",
            "deal_size_avg_usd": 200_000.0,
            "relationship_depth": 2,
            "known_competitors_present": 0,
            "incumbent_vendor": None,
            "rfp_active": False,
        }
        result = score_target(hot, LIVE_EVENTS_ICP)
        assert result["scores"]["composite"] >= 70.0

    def test_cold_deal_scores_low_composite(self):
        """Inactive, declining, wrong vertical, heavy competition → should score below 40."""
        cold = {
            "id": "cold-001",
            "name": "Stranded Corp",
            "vertical": "fintech",
            "geography": "UK-LDN",
            "employee_count": 10_000,
            "events_last_90d": 0,
            "events_prior_90d": 8,
            "announcements_last_30d": 0,
            "job_postings_active": 0,
            "last_active_date": "2024-01-01",
            "deal_size_avg_usd": 5_000.0,
            "relationship_depth": 0,
            "known_competitors_present": 5,
            "incumbent_vendor": "Goliath",
            "rfp_active": True,
        }
        result = score_target(cold, LIVE_EVENTS_ICP)
        assert result["scores"]["composite"] < 40.0

    def test_icp_mismatch_between_gaming_and_live_events(self):
        """Same record scored against two different ICPs produces different profile_fit."""
        result_live = score_target(FULL_RECORD, LIVE_EVENTS_ICP)
        result_gaming = score_target(FULL_RECORD, GAMING_ICP)
        assert result_live["scores"]["profile_fit"] > result_gaming["scores"]["profile_fit"]

    def test_rfp_penalty_visible_in_rationale(self):
        record = {**FULL_RECORD, "rfp_active": True, "incumbent_vendor": "RivalCo"}
        result = score_target(record, LIVE_EVENTS_ICP)
        assert "RFP" in result["rationale"] or "rfp" in result["rationale"].lower()

    def test_deterministic_output(self):
        """Same inputs must produce identical scores."""
        r1 = score_target(FULL_RECORD, LIVE_EVENTS_ICP)
        r2 = score_target(FULL_RECORD, LIVE_EVENTS_ICP)
        assert r1["scores"] == r2["scores"]
        assert r1["confidence"] == r2["confidence"]
        assert r1["rationale"] == r2["rationale"]
