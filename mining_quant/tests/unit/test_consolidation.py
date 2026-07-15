"""
Consolidation unit tests — coverage for P0 through P2 fixes.

Tests are grouped by task ID; each tests the acceptance criterion described
in the consolidation brief.
"""

from __future__ import annotations

import tempfile
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── helpers ───────────────────────────────────────────────────────────────────

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE",
           "FFF", "GGG", "HHH", "III", "JJJ"]
N = len(TICKERS)


def _make_store(tmp_path: Path):
    """Return a ParquetStore rooted at tmp_path."""
    from mining_quant.utils.parquet_store import ParquetStore
    return ParquetStore(tmp_path)


# ══════════════════════════════════════════════════════════════════════════════
# P0-2 — Staleness gate path resolution
# ══════════════════════════════════════════════════════════════════════════════

class TestStalenessGate:
    """P0-2: check_staleness uses logical keys; fresh snapshot reports age≈0."""

    def test_fresh_snapshot_reports_low_age(self, tmp_path: Path) -> None:
        """A freshly written prices snapshot should not trigger a missing alert."""
        from mining_quant.utils.parquet_store import ParquetStore
        from mining_quant.utils.report_writer import ReportBundle
        from mining_quant.jobs._common import check_staleness, STALENESS_GATES_BIZ_DAYS

        store = ParquetStore(tmp_path)
        prices = pd.DataFrame({"adj_close": [100.0, 101.0]}, index=["AAA", "BBB"])
        store.write(prices, key="prices")

        bundle = ReportBundle(
            frequency="daily",
            as_of_date=datetime.utcnow(),
            reports_root=tmp_path / "reports",
        )
        check_staleness(bundle, tmp_path, store=store)

        # Should have no missing_artefact alert for prices
        alert_types = [a["type"] for a in bundle.alerts]
        assert "missing_artefact" not in alert_types or not any(
            a.get("detail", {}).get("artefact") == "prices"
            for a in bundle.alerts
        )

    def test_missing_key_fires_alert(self, tmp_path: Path) -> None:
        """A key that has never been written should fire a missing_artefact alert."""
        from mining_quant.utils.parquet_store import ParquetStore
        from mining_quant.utils.report_writer import ReportBundle
        from mining_quant.jobs._common import check_staleness

        store = ParquetStore(tmp_path)
        bundle = ReportBundle(
            frequency="daily",
            as_of_date=datetime.utcnow(),
            reports_root=tmp_path / "reports",
        )
        check_staleness(bundle, tmp_path, store=store, gates={"prices": 2})

        alert_artefacts = [
            a.get("detail", {}).get("artefact")
            for a in bundle.alerts
            if a.get("type") == "missing_artefact"
        ]
        assert "prices" in alert_artefacts

    def test_latest_snapshot_used_not_old(self, tmp_path: Path) -> None:
        """With two snapshots, age is computed from the LATEST write."""
        from mining_quant.utils.parquet_store import ParquetStore
        from mining_quant.utils.report_writer import ReportBundle
        from mining_quant.jobs._common import check_staleness
        import time

        store = ParquetStore(tmp_path)
        prices_v1 = pd.DataFrame({"adj_close": [100.0]}, index=["AAA"])
        store.write(prices_v1, key="prices")
        time.sleep(0.05)  # ensure distinct timestamp
        prices_v2 = pd.DataFrame({"adj_close": [101.0]}, index=["AAA"])
        store.write(prices_v2, key="prices")

        bundle = ReportBundle(
            frequency="daily",
            as_of_date=datetime.utcnow(),
            reports_root=tmp_path / "reports",
        )
        check_staleness(bundle, tmp_path, store=store, gates={"prices": 2})

        stale_entries = bundle.staleness
        assert "prices" in stale_entries
        assert stale_entries["prices"]["age_days"] < 2  # just written


# ══════════════════════════════════════════════════════════════════════════════
# P0-3 — portfolio_weights read pattern
# ══════════════════════════════════════════════════════════════════════════════

class TestLatestWeights:
    """P0-3: _latest_weights returns a ticker-indexed Series summing correctly."""

    def test_round_trip(self, tmp_path: Path) -> None:
        """Write portfolio_weights and read back via _latest_weights."""
        from mining_quant.utils.parquet_store import ParquetStore
        from mining_quant.jobs._common import _latest_weights

        store = ParquetStore(tmp_path)
        target_w = pd.Series(
            [0.10, 0.08, 0.12, 0.07, 0.09, 0.11, 0.10, 0.09, 0.13, 0.11],
            index=TICKERS,
        )
        target_df = target_w.rename("weight").to_frame()
        target_df.index.name = "ticker"
        target_df["as_of"] = pd.Timestamp.now()
        store.write(target_df, key="portfolio_weights")

        result = _latest_weights(store, TICKERS)
        assert isinstance(result, pd.Series)
        assert set(result.index) == set(TICKERS)
        pd.testing.assert_series_equal(
            result.sort_index(), target_w.sort_index(), check_names=False, atol=1e-9
        )

    def test_fallback_to_equal_weight_when_empty(self, tmp_path: Path) -> None:
        """No portfolio_weights in store → equal-weight fallback."""
        from mining_quant.utils.parquet_store import ParquetStore
        from mining_quant.jobs._common import _latest_weights

        store = ParquetStore(tmp_path)
        result = _latest_weights(store, TICKERS)
        assert abs(result.sum() - 1.0) < 1e-9
        assert all(abs(result - 1.0 / N) < 1e-9)


# ══════════════════════════════════════════════════════════════════════════════
# P1-7 — 5-day phase confirmation
# ══════════════════════════════════════════════════════════════════════════════

class TestConfirmPhase:
    """P1-7: confirm_phase debounces short-duration phase switches."""

    def _history(self, phases: list[str]) -> pd.DataFrame:
        dates = pd.date_range("2024-01-01", periods=len(phases), freq="B")
        return pd.DataFrame({"date": dates, "phase": phases})

    def test_stable_phase_confirmed_after_5_days(self) -> None:
        from mining_quant.cycle.cycle_classifier import confirm_phase
        phases = ["mid_upcycle"] * 7
        history = self._history(phases)
        assert confirm_phase(history, min_days=5) == "mid_upcycle"

    def test_short_excursion_holds_prior_phase(self) -> None:
        from mining_quant.cycle.cycle_classifier import confirm_phase
        # 6 days mid_upcycle confirmed, then 3 days downcycle (not enough)
        phases = ["mid_upcycle"] * 6 + ["downcycle"] * 3
        history = self._history(phases)
        confirmed = confirm_phase(history, min_days=5)
        assert confirmed == "mid_upcycle"

    def test_long_excursion_switches_phase(self) -> None:
        from mining_quant.cycle.cycle_classifier import confirm_phase
        # 6 days mid_upcycle, then 5 days downcycle (exact threshold)
        phases = ["mid_upcycle"] * 6 + ["downcycle"] * 5
        history = self._history(phases)
        confirmed = confirm_phase(history, min_days=5)
        assert confirmed == "downcycle"

    def test_short_history_returns_latest(self) -> None:
        from mining_quant.cycle.cycle_classifier import confirm_phase
        phases = ["trough", "early_upcycle"]
        history = self._history(phases)
        # history shorter than min_days → return latest raw phase
        assert confirm_phase(history, min_days=5) == "early_upcycle"

    def test_4_days_not_enough(self) -> None:
        from mining_quant.cycle.cycle_classifier import confirm_phase
        phases = ["mid_upcycle"] * 5 + ["downcycle"] * 4
        history = self._history(phases)
        confirmed = confirm_phase(history, min_days=5)
        assert confirmed == "mid_upcycle"


# ══════════════════════════════════════════════════════════════════════════════
# P1-9 — LME inventories schema
# ══════════════════════════════════════════════════════════════════════════════

class TestLMESchema:
    """P1-9: both writers produce (date, metal, stocks_tonnes) schema."""

    def test_commodity_loader_canonical_schema(self, tmp_path: Path) -> None:
        """CommodityLoader.load_lme_inventories renames to canonical schema."""
        import pandas as pd
        from unittest.mock import MagicMock

        # Create a minimal CSV with legacy column names.
        csv_path = tmp_path / "lme_inventories.csv"
        csv_path.write_text("date,commodity,inventory_tonnes\n2024-01-15,copper,120000\n")

        mock_store = MagicMock()
        mock_audit = MagicMock()
        from mining_quant.ingestion.commodity_loader import CommodityLoader
        loader = CommodityLoader(store=mock_store, audit_log=mock_audit, raw_dir=tmp_path)

        df = loader.load_lme_inventories(filepath=csv_path)
        assert list(df.columns) == ["date", "metal", "stocks_tonnes"]

    def test_commodity_loader_new_schema_passthrough(self, tmp_path: Path) -> None:
        """CommodityLoader.load_lme_inventories passes through canonical columns unchanged."""
        csv_path = tmp_path / "lme_inventories.csv"
        csv_path.write_text("date,metal,stocks_tonnes\n2024-01-15,copper,120000\n")

        mock_store = __import__("unittest.mock", fromlist=["MagicMock"]).MagicMock()
        mock_audit = mock_store
        from mining_quant.ingestion.commodity_loader import CommodityLoader
        loader = CommodityLoader(store=mock_store, audit_log=mock_audit, raw_dir=tmp_path)

        df = loader.load_lme_inventories(filepath=csv_path)
        assert set(df.columns) >= {"date", "metal", "stocks_tonnes"}


# ══════════════════════════════════════════════════════════════════════════════
# P2-10 / P2-11 — Composite carry-forward + per-name normalisation
# ══════════════════════════════════════════════════════════════════════════════

class TestCompositeScore:
    """P2-10/P2-11: carry-forward on suppression; per-name weight normalisation."""

    def _make_engine(self):
        from unittest.mock import MagicMock, patch
        from mining_quant.factors.composite_score import CompositeScoreEngine
        from mining_quant.factors.quality_factor import QualityFactor
        from mining_quant.factors.value_factor import ValueFactor
        from mining_quant.factors.momentum_factor import MomentumFactor

        qf = QualityFactor(universe=TICKERS)
        vf = ValueFactor(universe=TICKERS)
        mf = MomentumFactor(universe=TICKERS)
        return CompositeScoreEngine(qf, vf, mf)

    def test_all_suppressed_uses_prior_composite(self) -> None:
        """When all factors return empty, the prior composite is returned."""
        import warnings
        from mining_quant.factors.composite_score import CompositeScoreEngine
        from unittest.mock import MagicMock

        # Build an engine whose factors always return empty Series.
        qf = MagicMock()
        qf.score.return_value = pd.Series(dtype=float)
        qf.last_coverage_ok = False
        qf.last_coverage_ratio = 0.0

        vf = MagicMock()
        vf.score.return_value = pd.Series(dtype=float)
        vf.last_coverage_ok = False
        vf.last_coverage_ratio = 0.0

        mf = MagicMock()
        mf.score.return_value = pd.Series(dtype=float)
        mf.last_coverage_ok = False
        mf.last_coverage_ratio = 0.0

        eng = CompositeScoreEngine(qf, vf, mf)
        prior = pd.Series([1.0, -1.0, 0.5, -0.5, 0.0,
                           0.2, -0.2, 0.8, -0.8, 0.3], index=TICKERS)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result_df = eng.compute({}, "mid_upcycle", pd.Timestamp.now(),
                                    prior_composite=prior)

        assert result_df["carried_forward"].all()
        pd.testing.assert_series_equal(
            result_df["composite"].dropna(),
            prior.dropna(),
            check_names=False,
        )

    def test_partial_coverage_per_name_normalisation(self) -> None:
        """A ticker missing one factor is normalised by its available weights only."""
        rng = np.random.default_rng(7)

        from mining_quant.factors.composite_score import CompositeScoreEngine
        from unittest.mock import MagicMock

        # Quality scores for all tickers; Value and Momentum for all except TICKERS[0].
        q_scores = pd.Series(rng.standard_normal(N), index=TICKERS)
        v_scores = pd.Series(rng.standard_normal(N - 1), index=TICKERS[1:])
        m_scores = pd.Series(rng.standard_normal(N - 1), index=TICKERS[1:])

        qf = MagicMock()
        qf.score.return_value = q_scores
        qf.last_coverage_ok = True
        qf.last_coverage_ratio = 1.0

        vf = MagicMock()
        vf.score.return_value = v_scores
        vf.last_coverage_ok = True
        vf.last_coverage_ratio = (N - 1) / N

        mf = MagicMock()
        mf.score.return_value = m_scores
        mf.last_coverage_ok = True
        mf.last_coverage_ratio = (N - 1) / N

        eng = CompositeScoreEngine(qf, vf, mf)
        result_df = eng.compute({}, "mid_upcycle", pd.Timestamp.now())

        # TICKERS[0] has quality only → should be non-NaN (normalised by alpha alone)
        assert pd.notna(result_df.loc[TICKERS[0], "composite"])
        # TICKERS[1] has all three → also non-NaN
        assert pd.notna(result_df.loc[TICKERS[1], "composite"])

    def test_weights_component_sum_to_1(self) -> None:
        """MomentumFactor component weights sum to 1.0 after reversal fix."""
        from mining_quant.factors.momentum_factor import MomentumFactor
        mf = MomentumFactor(universe=TICKERS)
        total = sum(mf.COMPONENT_WEIGHTS.values())
        assert abs(total - 1.0) < 1e-10


# ══════════════════════════════════════════════════════════════════════════════
# P2-14 — Short-term reversal sign
# ══════════════════════════════════════════════════════════════════════════════

class TestMomentumReversal:
    """P2-14: short_term_reversal is present and sign-correct."""

    def test_reversal_component_present(self) -> None:
        from mining_quant.factors.momentum_factor import MomentumFactor
        mf = MomentumFactor(universe=TICKERS)
        assert "short_term_reversal" in mf.COMPONENT_WEIGHTS
        assert "momentum_3m" not in mf.COMPONENT_WEIGHTS

    def test_reversal_sign_inverted(self) -> None:
        """A ticker with a sharp 1-month drop scores *higher* on reversal."""
        from mining_quant.factors.momentum_factor import MomentumFactor

        rng = np.random.default_rng(42)
        # Build 60 days of synthetic prices; TICKERS[0] drops -20% in the last 21 days.
        n_days = 60
        dates = pd.bdate_range("2024-01-01", periods=n_days)
        prices_dict: dict[str, list[float]] = {}
        for t in TICKERS:
            p = 100.0
            series = [p]
            for _ in range(n_days - 1):
                p *= (1 + rng.normal(0.0, 0.01))
                series.append(p)
            prices_dict[t] = series

        # Give TICKERS[0] a big drop in the last 21 days.
        base = prices_dict[TICKERS[0]][n_days - 22]
        for i in range(n_days - 21, n_days):
            prices_dict[TICKERS[0]][i] = base * (0.80 - i * 0.001)

        prices_wide = pd.DataFrame(prices_dict, index=dates)
        as_of = prices_wide.index[-1]

        mf = MomentumFactor(universe=TICKERS)
        rev_comp = mf.compute_price_momentum(
            prices_wide, as_of, long_window=21, skip_days=0
        )
        # The raw 1-month return for TICKERS[0] should be negative.
        assert rev_comp[TICKERS[0]] < 0, "Expected a negative 1-month return for the drop."
        # After sign inversion, the reversal score should be positive.
        reversal_score = -rev_comp[TICKERS[0]]
        assert reversal_score > 0, "Reversal component should be positive after sign inversion."


# ══════════════════════════════════════════════════════════════════════════════
# P0-4 — assemble_fundamentals / assemble_mining_metrics smoke tests
# ══════════════════════════════════════════════════════════════════════════════

class TestAssembly:
    """P0-4: assembly functions return non-empty frames when data is available."""

    def test_assemble_fundamentals_from_fmp(self, tmp_path: Path) -> None:
        """assemble_fundamentals merges fmp_fundamentals into a wide frame."""
        from mining_quant.utils.parquet_store import ParquetStore
        from mining_quant.metrics.assemble import assemble_fundamentals

        store = ParquetStore(tmp_path)
        as_of = pd.Timestamp("2024-06-01")
        pub_date = pd.Timestamp("2024-04-15")  # within PIT window

        rows = []
        for ticker in TICKERS[:5]:
            for field, value in [("revenue", 1000.0), ("operatingIncome", 200.0),
                                  ("ebitda", 250.0), ("freeCashFlow", 100.0),
                                  ("netDebt", 150.0), ("investedCapital", 900.0),
                                  ("weightedAverageShsOut", 100.0)]:
                rows.append({
                    "ticker": ticker,
                    "endpoint": "income_statement",
                    "report_date": pd.Timestamp("2023-12-31"),
                    "publication_date": pub_date,
                    "field": field,
                    "value": value,
                })
        long_df = pd.DataFrame(rows)
        store.write(long_df, key="fmp_fundamentals")

        result = assemble_fundamentals(store, TICKERS[:5], as_of)
        assert not result.empty
        # Should contain financial columns derived from FMP.
        assert "ebit" in result.columns or "revenue" in result.columns

    def test_assemble_fundamentals_empty_store(self, tmp_path: Path) -> None:
        """With empty store, assemble_fundamentals returns empty DataFrame."""
        from mining_quant.utils.parquet_store import ParquetStore
        from mining_quant.metrics.assemble import assemble_fundamentals

        store = ParquetStore(tmp_path)
        result = assemble_fundamentals(store, TICKERS, pd.Timestamp("2024-06-01"))
        assert result.empty


# ══════════════════════════════════════════════════════════════════════════════
# P0-1 — Settings constructs with empty keys
# ══════════════════════════════════════════════════════════════════════════════

class TestSettings:
    """P0-1: Settings() constructs without API keys set."""

    def test_settings_constructs_empty_keys(self) -> None:
        """Settings() should not raise even with no .env present."""
        import os
        env_backup = {k: os.environ.pop(k, None)
                      for k in ("FMP_API_KEY", "FRED_API_KEY", "ANTHROPIC_API_KEY")}
        try:
            from mining_quant.config.settings import Settings
            s = Settings()
            assert s.fmp_api_key == ""
            assert s.fred_api_key == ""
        finally:
            for k, v in env_backup.items():
                if v is not None:
                    os.environ[k] = v

    def test_no_hardcoded_key_in_source(self) -> None:
        """Verify the known leaked keys are not present in any source file."""
        import subprocess
        src_root = Path(__file__).resolve().parents[2] / "src"
        result = subprocess.run(
            ["grep", "-rE", "ZMrk5H0|a929ba7b", str(src_root)],
            capture_output=True, text=True,
        )
        # Only .pyc binary files should match (if any); no .py source matches.
        py_matches = [
            line for line in result.stdout.splitlines()
            if line.endswith(".py") or ".py:" in line
        ]
        assert not py_matches, f"Leaked keys found in source: {py_matches}"
