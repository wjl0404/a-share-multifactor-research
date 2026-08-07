from __future__ import annotations

import sys
import tempfile
import unittest
import json
from argparse import Namespace
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from cn_multifactor.attribution import (
    build_equal_weight_benchmark,
    compute_return_attribution,
    compute_relative_group_attribution,
    compute_relative_style_attribution,
    compute_style_return_attribution,
    load_configured_benchmark_weights,
    load_or_build_benchmark_weights,
    read_benchmark_weights_csv,
    save_attribution_outputs,
)
from cn_multifactor.audit import (
    audit_daily_status_coverage,
    audit_eligibility_funnel,
    audit_factor_coverage,
    audit_fundamentals_file,
    audit_price_coverage,
)
from cn_multifactor.backtest import build_executed_weights
from cn_multifactor.data import (
    MarketData,
    apply_daily_status_overrides,
    frames_to_market_data,
    load_fundamental_factor_frames,
    load_market_data,
    normalize_daily_status_frame,
    normalize_fundamentals_frame,
)
from cn_multifactor.downloaders import (
    derive_daily_status_from_price_csvs,
    merge_fundamentals_and_valuation,
    merge_fundamentals_with_announcements,
    normalize_disclosure_report_frame,
    normalize_financial_indicator_frame,
    normalize_index_weight_frame,
    normalize_limit_pool_frame,
    normalize_valuation_frame,
)
from cn_multifactor.diagnostics import (
    build_factor_diagnostic_tables,
    save_factor_diagnostics,
    summarize_factor_observations_by_period,
    summarize_factor_stability,
)
from cn_multifactor.factors import build_eligibility_mask, build_tradeability_masks
from cn_multifactor.optimizer import optimize_linear_weights
from cn_multifactor.strategy import build_long_only_weights
from cn_multifactor.universe import load_universe_membership, load_universe_symbols, normalize_universe_pit_csv, normalize_universe_pit_frame
from run_factor_set_comparison import summarize_run
from run_data_audit import main as run_data_audit_main
from run_attribution import build_model_reconciliation_summary, save_model_reconciliation_summary
from run_parameter_grid import build_parameter_grid_manifest
from run_research_audit import build_audit_steps, build_research_audit_summary, has_configured_fundamental_factors, render_research_audit_report
from summarize_experiments import parse_experiment_specs, render_experiment_report, summarize_experiments
from run_universe_comparison import add_deltas, build_universe_variants


class OptimizerTests(unittest.TestCase):
    def test_optimizer_respects_symbol_group_and_name_caps(self) -> None:
        scores = pd.Series({"A": 3.0, "B": 2.0, "C": 1.0, "D": 0.5})
        metadata = pd.DataFrame(
            {
                "symbol": ["A", "B", "C", "D"],
                "industry": ["Tech", "Tech", "Bank", "Bank"],
                "board": ["Main", "Main", "ChiNext", "ChiNext"],
            }
        ).set_index("symbol", drop=False)

        weights = optimize_linear_weights(
            scores=scores,
            top_n=3,
            max_weight=0.4,
            constraints={"enabled": True, "industry_max_weight": 0.5, "board_max_weight": 0.7},
            metadata=metadata,
        )

        self.assertLessEqual(len(weights), 3)
        self.assertLessEqual(float(weights.max()), 0.4 + 1e-12)
        self.assertLessEqual(float(weights.reindex(["A", "B"]).sum()), 0.5 + 1e-12)
        self.assertLessEqual(float(weights.reindex(["A", "B"]).sum()), 0.7 + 1e-12)

    def test_optimizer_respects_reference_industry_active_limit(self) -> None:
        scores = pd.Series({"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0})
        metadata = pd.DataFrame(
            {
                "symbol": ["A", "B", "C", "D"],
                "industry": ["Tech", "Tech", "Bank", "Bank"],
                "board": ["Main", "Main", "Main", "Main"],
            }
        ).set_index("symbol", drop=False)

        weights = optimize_linear_weights(
            scores=scores,
            top_n=4,
            max_weight=1.0,
            constraints={
                "enabled": True,
                "industry_max_weight": 1.0,
                "industry_active_weight_limit": 0.10,
            },
            metadata=metadata,
            reference_group_weights={"industry": pd.Series({"Tech": 0.25, "Bank": 0.75})},
        )

        self.assertLessEqual(float(weights.reindex(["A", "B"]).sum()), 0.35 + 1e-12)
        self.assertAlmostEqual(float(weights.sum()), 1.0)

    def test_optimizer_respects_style_exposure_limit(self) -> None:
        scores = pd.Series({"A": 3.0, "B": 2.0})

        weights = optimize_linear_weights(
            scores=scores,
            top_n=2,
            max_weight=1.0,
            constraints={"enabled": True, "style_exposure_limits": {"momentum": 0.5}},
            style_exposures={"momentum": pd.Series({"A": 2.0, "B": -1.0})},
            reference_style_exposures=pd.Series({"momentum": 0.0}),
        )

        style_exposure = float((weights * pd.Series({"A": 2.0, "B": -1.0}).reindex(weights.index)).sum())
        self.assertLessEqual(float(weights.loc["A"]), 0.25 + 1e-12)
        self.assertLessEqual(abs(style_exposure), 0.5 + 1e-12)
        self.assertAlmostEqual(float(weights.sum()), 1.0)

    def test_turnover_buffer_can_keep_existing_holding(self) -> None:
        scores = pd.Series({"A": 1.00, "B": 1.05})
        previous = pd.Series({"A": 0.5, "B": 0.0})

        without_buffer = optimize_linear_weights(
            scores=scores,
            top_n=1,
            max_weight=1.0,
            constraints={"enabled": False},
            previous_weights=previous,
            turnover_buffer=0.0,
        )
        with_buffer = optimize_linear_weights(
            scores=scores,
            top_n=1,
            max_weight=1.0,
            constraints={"enabled": False},
            previous_weights=previous,
            turnover_buffer=0.10,
        )

        self.assertIn("B", without_buffer.index)
        self.assertIn("A", with_buffer.index)

    def test_max_turnover_limits_one_way_rotation(self) -> None:
        scores = pd.Series({"A": 1.0, "B": 2.0})
        previous = pd.Series({"A": 1.0, "B": 0.0})

        weights = optimize_linear_weights(
            scores=scores,
            top_n=1,
            max_weight=1.0,
            constraints={"enabled": False},
            previous_weights=previous,
            max_turnover=0.25,
        )

        self.assertAlmostEqual(float(weights.loc["A"]), 0.75)
        self.assertAlmostEqual(float(weights.loc["B"]), 0.25)

    def test_max_turnover_does_not_slow_initial_deployment(self) -> None:
        scores = pd.Series({"A": 1.0, "B": 2.0})
        previous = pd.Series({"A": 0.0, "B": 0.0})

        weights = optimize_linear_weights(
            scores=scores,
            top_n=1,
            max_weight=1.0,
            constraints={"enabled": False},
            previous_weights=previous,
            max_turnover=0.25,
        )

        self.assertNotIn("A", weights.index)
        self.assertAlmostEqual(float(weights.loc["B"]), 1.0)

    def test_long_only_weights_use_benchmark_group_reference_for_active_caps(self) -> None:
        date = pd.Timestamp("2024-01-31")
        score = pd.DataFrame(
            {"A": [4.0], "B": [3.0], "C": [2.0], "D": [1.0]},
            index=pd.DatetimeIndex([date]),
        )
        eligible = pd.DataFrame(True, index=score.index, columns=score.columns)
        exposure = pd.Series(1.0, index=score.index)
        metadata = pd.DataFrame(
            {
                "symbol": ["A", "B", "C", "D"],
                "industry": ["Tech", "Tech", "Bank", "Bank"],
                "board": ["Main", "Main", "Main", "Main"],
            }
        ).set_index("symbol", drop=False)
        benchmark_weights = pd.DataFrame(
            {"A": [0.10], "B": [0.10], "C": [0.40], "D": [0.40]},
            index=score.index,
        )
        config = {
            "strategy": {
                "rebalance": "monthly",
                "top_n": 4,
                "weighting": "optimized",
                "max_weight": 1.0,
            },
            "portfolio_constraints": {
                "enabled": True,
                "industry_max_weight": 1.0,
                "industry_active_weight_limit": 0.10,
                "board_max_weight": 1.0,
                "relax_if_short": False,
            },
        }

        weights = build_long_only_weights(
            score=score,
            eligible=eligible,
            exposure=exposure,
            config=config,
            metadata=metadata,
            benchmark_weights=benchmark_weights,
        )

        self.assertAlmostEqual(float(weights.loc[date, ["A", "B"]].sum()), 0.30)
        self.assertAlmostEqual(float(weights.loc[date].sum()), 1.0)


class ExecutionTests(unittest.TestCase):
    def test_execution_blocks_next_day_buy(self) -> None:
        dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
        target = pd.DataFrame({"A": [1.0, 0.0, 0.0]}, index=dates)
        buyable = pd.DataFrame(True, index=dates, columns=target.columns)
        sellable = pd.DataFrame(True, index=dates, columns=target.columns)
        buyable.loc[dates[1], "A"] = False

        actual, blocked_buy, blocked_sell = build_executed_weights(target, buyable=buyable, sellable=sellable)

        self.assertEqual(float(actual.loc[dates[1], "A"]), 0.0)
        self.assertEqual(float(blocked_buy.loc[dates[1]]), 1.0)
        self.assertEqual(float(blocked_sell.loc[dates[1]]), 0.0)

    def test_execution_blocks_next_day_sell_and_keeps_position(self) -> None:
        dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
        target = pd.DataFrame({"A": [1.0, 0.0, 0.0]}, index=dates)
        buyable = pd.DataFrame(True, index=dates, columns=target.columns)
        sellable = pd.DataFrame(True, index=dates, columns=target.columns)
        sellable.loc[dates[2], "A"] = False

        actual, blocked_buy, blocked_sell = build_executed_weights(target, buyable=buyable, sellable=sellable)

        self.assertEqual(float(actual.loc[dates[1], "A"]), 1.0)
        self.assertEqual(float(actual.loc[dates[2], "A"]), 1.0)
        self.assertEqual(float(blocked_buy.loc[dates[1]]), 0.0)
        self.assertEqual(float(blocked_sell.loc[dates[2]]), 1.0)


class MarketDataTests(unittest.TestCase):
    def test_missing_symbol_trade_day_is_paused_and_resume_return_is_preserved(self) -> None:
        all_dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
        stock_dates = pd.to_datetime(["2024-01-02", "2024-01-04"])
        frames = {
            "000300.SH": pd.DataFrame(
                {
                    "open": [100.0, 101.0, 102.0],
                    "high": [100.0, 101.0, 102.0],
                    "low": [100.0, 101.0, 102.0],
                    "close": [100.0, 101.0, 102.0],
                    "volume": [1.0, 1.0, 1.0],
                    "amount": [100.0, 101.0, 102.0],
                    "pre_close": [pd.NA, 100.0, 101.0],
                    "limit_up": [pd.NA, pd.NA, pd.NA],
                    "limit_down": [pd.NA, pd.NA, pd.NA],
                    "is_st": [False, False, False],
                    "paused": [False, False, False],
                },
                index=all_dates,
            ),
            "000001.SZ": pd.DataFrame(
                {
                    "open": [10.0, 11.0],
                    "high": [10.0, 11.0],
                    "low": [10.0, 11.0],
                    "close": [10.0, 11.0],
                    "volume": [1.0, 1.0],
                    "amount": [10.0, 11.0],
                    "pre_close": [pd.NA, 10.0],
                    "limit_up": [pd.NA, pd.NA],
                    "limit_down": [pd.NA, pd.NA],
                    "is_st": [False, False],
                    "paused": [False, False],
                },
                index=stock_dates,
            ),
        }

        market_data = frames_to_market_data(frames)
        returns = market_data.close.pct_change(fill_method=None).fillna(0.0)

        self.assertTrue(bool(market_data.paused.loc[all_dates[1], "000001.SZ"]))
        self.assertAlmostEqual(float(market_data.volume.loc[all_dates[1], "000001.SZ"]), 0.0)
        self.assertAlmostEqual(float(market_data.close.loc[all_dates[1], "000001.SZ"]), 10.0)
        self.assertAlmostEqual(float(returns.loc[all_dates[1], "000001.SZ"]), 0.0)
        self.assertAlmostEqual(float(returns.loc[all_dates[2], "000001.SZ"]), 0.10)

    def test_tradeability_uses_board_specific_limit_pct_after_effective_date(self) -> None:
        dates = pd.to_datetime(["2020-08-21", "2020-08-24"])
        columns = pd.Index(["300750.SZ"])
        close = pd.DataFrame({"300750.SZ": [115.0, 115.0]}, index=dates)
        market_data = MarketData(
            open=close.copy(),
            high=close.copy(),
            low=close.copy(),
            close=close,
            volume=pd.DataFrame(1.0, index=dates, columns=columns),
            amount=pd.DataFrame(115.0, index=dates, columns=columns),
            pre_close=pd.DataFrame(100.0, index=dates, columns=columns),
            limit_up=pd.DataFrame(pd.NA, index=dates, columns=columns),
            limit_down=pd.DataFrame(pd.NA, index=dates, columns=columns),
            is_st=pd.DataFrame(False, index=dates, columns=columns),
            paused=pd.DataFrame(False, index=dates, columns=columns),
        )
        config = {
            "strategy": {
                "limit_up_pct": 0.10,
                "limit_down_pct": 0.10,
                "limit_pct_by_board": {"ChiNext": 0.20},
                "limit_pct_effective_dates": {"ChiNext": "2020-08-24"},
                "limit_buffer": 0.003,
            }
        }

        masks = build_tradeability_masks(market_data, config)

        self.assertFalse(bool(masks["buyable"].loc[dates[0], "300750.SZ"]))
        self.assertTrue(bool(masks["near_limit_up"].loc[dates[0], "300750.SZ"]))
        self.assertTrue(bool(masks["buyable"].loc[dates[1], "300750.SZ"]))
        self.assertFalse(bool(masks["near_limit_up"].loc[dates[1], "300750.SZ"]))

    def test_daily_status_file_overrides_limits_st_and_paused_flags(self) -> None:
        dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
        columns = pd.Index(["300750.SZ", "000001.SZ"])
        close = pd.DataFrame({"300750.SZ": [115.0, 100.0], "000001.SZ": [10.0, 10.0]}, index=dates)
        market_data = MarketData(
            open=close.copy(),
            high=close.copy(),
            low=close.copy(),
            close=close,
            volume=pd.DataFrame(1.0, index=dates, columns=columns),
            amount=pd.DataFrame(100.0, index=dates, columns=columns),
            pre_close=pd.DataFrame({"300750.SZ": [100.0, 115.0], "000001.SZ": [10.0, 10.0]}, index=dates),
            limit_up=pd.DataFrame(pd.NA, index=dates, columns=columns),
            limit_down=pd.DataFrame(pd.NA, index=dates, columns=columns),
            is_st=pd.DataFrame(False, index=dates, columns=columns),
            paused=pd.DataFrame(False, index=dates, columns=columns),
        )
        config = {
            "strategy": {
                "limit_up_pct": 0.10,
                "limit_down_pct": 0.10,
                "limit_pct_by_board": {"ChiNext": 0.20},
                "limit_pct_effective_dates": {"ChiNext": "2020-08-24"},
                "limit_buffer": 0.003,
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "daily_status.csv"
            path.write_text(
                "Date,code,LimitUp,LimitDown,IsST,Paused\n"
                "2024-01-02,300750,110,90,0,0\n"
                "2024-01-03,000001,,,,1\n"
                "2024-01-03,300750,,,1,0\n",
                encoding="utf-8",
            )
            enriched = apply_daily_status_overrides(market_data, path)

        masks = build_tradeability_masks(enriched, config)

        self.assertAlmostEqual(float(enriched.limit_up.loc[dates[0], "300750.SZ"]), 110.0)
        self.assertTrue(bool(masks["near_limit_up"].loc[dates[0], "300750.SZ"]))
        self.assertFalse(bool(masks["buyable"].loc[dates[0], "300750.SZ"]))
        self.assertTrue(bool(enriched.paused.loc[dates[1], "000001.SZ"]))
        self.assertFalse(bool(masks["active"].loc[dates[1], "000001.SZ"]))
        self.assertTrue(bool(enriched.is_st.loc[dates[1], "300750.SZ"]))
        self.assertFalse(bool(masks["active"].loc[dates[1], "300750.SZ"]))

    def test_missing_daily_status_file_raises_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prices = root / "prices"
            prices.mkdir()
            (prices / "000300.SH.csv").write_text(
                "Date,Open,High,Low,Close,Volume,Amount\n"
                "2024-01-01,100,100,100,100,1,100\n",
                encoding="utf-8",
            )
            config = {
                "_project_root": str(root),
                "data": {
                    "source": "csv",
                    "csv_dir": "prices",
                    "daily_status_file": "status/missing.csv",
                    "start": "2024-01-01",
                    "end": "2024-01-02",
                },
                "strategy": {"benchmark": "000300.SH"},
                "universe": {"tickers": [], "file": None},
            }

            with self.assertRaises(FileNotFoundError):
                load_market_data(config)

    def test_load_market_data_applies_daily_status_file_from_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            prices = root / "prices"
            status = root / "status"
            prices.mkdir()
            status.mkdir()
            (prices / "000300.SH.csv").write_text(
                "Date,Open,High,Low,Close,Volume,Amount\n"
                "2024-01-02,100,100,100,100,1,100\n",
                encoding="utf-8",
            )
            (prices / "000001.SZ.csv").write_text(
                "Date,Open,High,Low,Close,Volume,Amount\n"
                "2024-01-02,10,10,10,10,1,10\n",
                encoding="utf-8",
            )
            (status / "daily_status.csv").write_text(
                "Date,code,Paused\n"
                "2024-01-02,000001,1\n",
                encoding="utf-8",
            )
            config = {
                "_project_root": str(root),
                "data": {
                    "source": "csv",
                    "csv_dir": "prices",
                    "daily_status_file": "status/daily_status.csv",
                    "start": "2024-01-02",
                    "end": "2024-01-02",
                },
                "strategy": {"benchmark": "000300.SH"},
                "universe": {"tickers": ["000001.SZ"], "file": None},
            }

            market_data = load_market_data(config)

        self.assertTrue(bool(market_data.paused.loc[pd.Timestamp("2024-01-02"), "000001.SZ"]))

    def test_normalize_daily_status_long_vendor_frame(self) -> None:
        raw = pd.DataFrame(
            {
                "trade_date": ["2024-01-02", "2024-01-02", "bad-date"],
                "证券代码": ["000001", "300750", "600000"],
                "涨停价": ["12.10", "132.00", "11.00"],
                "跌停价": ["9.90", "88.00", "9.00"],
                "是否ST": ["否", "是", "否"],
                "是否停牌": ["正常", "停牌", "正常"],
            }
        )

        normalized = normalize_daily_status_frame(raw)

        self.assertEqual(normalized["code"].tolist(), ["000001.SZ", "300750.SZ"])
        self.assertEqual(normalized["Date"].tolist(), ["2024-01-02", "2024-01-02"])
        self.assertAlmostEqual(float(normalized.loc[normalized["code"] == "000001.SZ", "LimitUp"].iloc[0]), 12.10)
        self.assertFalse(bool(normalized.loc[normalized["code"] == "000001.SZ", "IsST"].iloc[0]))
        self.assertTrue(bool(normalized.loc[normalized["code"] == "300750.SZ", "IsST"].iloc[0]))
        self.assertTrue(bool(normalized.loc[normalized["code"] == "300750.SZ", "Paused"].iloc[0]))

    def test_normalize_daily_status_wide_vendor_frame(self) -> None:
        raw = pd.DataFrame(
            {
                "Date": ["2024-01-02", "2024-01-03"],
                "000001_LimitUp": ["12.10", "12.43"],
                "000001_LimitDown": ["9.90", "10.17"],
                "Paused_000001": ["0", "1"],
                "300750_IsST": ["0", "1"],
                "300750_LimitUp": ["132.00", "158.40"],
            }
        )

        normalized = normalize_daily_status_frame(raw)

        self.assertEqual(len(normalized), 4)
        row = normalized.loc[(normalized["Date"] == "2024-01-03") & (normalized["code"] == "000001.SZ")].iloc[0]
        self.assertAlmostEqual(float(row["LimitUp"]), 12.43)
        self.assertTrue(bool(row["Paused"]))
        row = normalized.loc[(normalized["Date"] == "2024-01-03") & (normalized["code"] == "300750.SZ")].iloc[0]
        self.assertTrue(bool(row["IsST"]))

    def test_normalize_akshare_limit_pool_frame_uses_latest_price_as_limit(self) -> None:
        raw = pd.DataFrame(
            {
                "代码": ["000001", "600000"],
                "名称": ["平安银行", "浦发银行"],
                "最新价": ["12.10", "11.00"],
            }
        )

        normalized = normalize_limit_pool_frame(raw, date="2024-01-02", side="up", symbols=["000001.SZ"])

        self.assertEqual(normalized["code"].tolist(), ["000001.SZ"])
        self.assertEqual(normalized["Date"].tolist(), ["2024-01-02"])
        self.assertAlmostEqual(float(normalized.loc[0, "LimitUp"]), 12.10)

    def test_derive_daily_status_from_price_csvs_marks_missing_and_zero_volume_days(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            prices = Path(tmpdir)
            (prices / "000001.SZ.csv").write_text(
                "Date,Open,High,Low,Close,Volume,Amount\n"
                "2024-01-02,10,10,10,10,1,10\n"
                "2024-01-04,11,11,11,11,1,11\n",
                encoding="utf-8",
            )
            (prices / "600000.SH.csv").write_text(
                "Date,Open,High,Low,Close,Volume,Amount\n"
                "2024-01-02,8,8,8,8,1,8\n"
                "2024-01-03,8,8,8,8,0,0\n"
                "2024-01-04,8,8,8,8,1,8\n",
                encoding="utf-8",
            )

            normalized = derive_daily_status_from_price_csvs(
                price_dir=prices,
                symbols=["000001.SZ", "600000.SH"],
                start="2024-01-02",
                end="2024-01-04",
            )

        rows = {(row["Date"], row["code"]): row for _, row in normalized.iterrows()}
        self.assertTrue(bool(rows[("2024-01-03", "000001.SZ")]["Paused"]))
        self.assertTrue(bool(rows[("2024-01-03", "600000.SH")]["Paused"]))
        self.assertNotIn(("2024-01-02", "000001.SZ"), rows)


class UniverseMembershipTests(unittest.TestCase):
    def test_load_universe_symbols_includes_pit_file_members(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "pit.csv").write_text(
                "StartDate,EndDate,symbol\n"
                "2024-01-02,,600000\n",
                encoding="utf-8",
            )
            config = {
                "_project_root": str(root),
                "universe": {
                    "file": None,
                    "tickers": ["000001.SZ"],
                    "symbol_column": "symbol",
                    "pit_file": "pit.csv",
                },
            }

            symbols = load_universe_symbols(config)

        self.assertEqual(symbols, ["000001.SZ", "600000.SH"])

    def test_snapshot_universe_membership_forward_fills_between_snapshots(self) -> None:
        dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])
        columns = pd.Index(["000001.SZ", "600000.SH"])
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "snapshot.csv").write_text(
                "Date,symbol\n"
                "2024-01-02,000001\n"
                "2024-01-04,600000\n",
                encoding="utf-8",
            )
            config = {
                "_project_root": str(root),
                "universe": {
                    "pit_file": "snapshot.csv",
                    "pit_format": "snapshot",
                    "symbol_column": "symbol",
                    "pit_date_column": "Date",
                },
            }

            membership = load_universe_membership(config, dates, columns)

        self.assertIsNotNone(membership)
        assert membership is not None
        self.assertFalse(bool(membership.loc[dates[0], "000001.SZ"]))
        self.assertTrue(bool(membership.loc[dates[1], "000001.SZ"]))
        self.assertTrue(bool(membership.loc[dates[2], "000001.SZ"]))
        self.assertFalse(bool(membership.loc[dates[2], "600000.SH"]))
        self.assertFalse(bool(membership.loc[dates[3], "000001.SZ"]))
        self.assertTrue(bool(membership.loc[dates[3], "600000.SH"]))

    def test_interval_universe_membership_respects_start_and_end_dates(self) -> None:
        dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])
        columns = pd.Index(["000001.SZ", "600000.SH"])
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "interval.csv").write_text(
                "symbol,StartDate,EndDate\n"
                "000001,2024-01-02,2024-01-03\n"
                "600000,2024-01-03,\n",
                encoding="utf-8",
            )
            config = {
                "_project_root": str(root),
                "universe": {
                    "pit_file": "interval.csv",
                    "pit_format": "interval",
                    "symbol_column": "symbol",
                    "pit_start_column": "StartDate",
                    "pit_end_column": "EndDate",
                },
            }

            membership = load_universe_membership(config, dates, columns)

        self.assertIsNotNone(membership)
        assert membership is not None
        self.assertFalse(bool(membership.loc[dates[0], "000001.SZ"]))
        self.assertTrue(bool(membership.loc[dates[1], "000001.SZ"]))
        self.assertTrue(bool(membership.loc[dates[2], "000001.SZ"]))
        self.assertFalse(bool(membership.loc[dates[3], "000001.SZ"]))
        self.assertFalse(bool(membership.loc[dates[1], "600000.SH"]))
        self.assertTrue(bool(membership.loc[dates[2], "600000.SH"]))
        self.assertTrue(bool(membership.loc[dates[3], "600000.SH"]))

    def test_eligibility_mask_applies_pit_universe(self) -> None:
        dates = pd.bdate_range("2024-01-02", periods=45)
        columns = pd.Index(["000001.SZ", "600000.SH"])
        close = pd.DataFrame({"000001.SZ": 10.0, "600000.SH": 12.0}, index=dates)
        market_data = MarketData(
            open=close.copy(),
            high=close.copy(),
            low=close.copy(),
            close=close,
            volume=pd.DataFrame(1000.0, index=dates, columns=columns),
            amount=pd.DataFrame(10000.0, index=dates, columns=columns),
            pre_close=close.shift(1).fillna(close),
            limit_up=pd.DataFrame(pd.NA, index=dates, columns=columns),
            limit_down=pd.DataFrame(pd.NA, index=dates, columns=columns),
            is_st=pd.DataFrame(False, index=dates, columns=columns),
            paused=pd.DataFrame(False, index=dates, columns=columns),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "pit.csv").write_text(
                "symbol,StartDate,EndDate\n"
                "000001,2024-01-02,\n",
                encoding="utf-8",
            )
            config = {
                "_project_root": str(root),
                "universe": {
                    "pit_file": "pit.csv",
                    "pit_format": "interval",
                    "symbol_column": "symbol",
                    "pit_start_column": "StartDate",
                    "pit_end_column": "EndDate",
                },
                "strategy": {
                    "benchmark": "000300.SH",
                    "min_price": 0.0,
                    "min_history_days": 1,
                    "min_amount_percentile": 0.0,
                    "limit_up_pct": 0.10,
                    "limit_down_pct": 0.10,
                    "limit_pct_by_board": {},
                    "limit_pct_effective_dates": {},
                    "limit_buffer": 0.003,
                    "exclude_symbols": [],
                },
            }

            eligible = build_eligibility_mask(market_data, config)

        self.assertTrue(bool(eligible.loc[dates[-1], "000001.SZ"]))
        self.assertFalse(bool(eligible.loc[dates[-1], "600000.SH"]))

    def test_normalize_universe_pit_frame_standardizes_snapshot_columns(self) -> None:
        raw = pd.DataFrame(
            {
                "trade_date": ["2024-01-02", "bad-date", "2024-01-03"],
                "证券代码": ["000001", "600000", "300750"],
                "name": ["A", "B", "C"],
            }
        )

        normalized = normalize_universe_pit_frame(raw, fmt="snapshot")

        self.assertEqual(normalized["Date"].tolist(), ["2024-01-02", "2024-01-03"])
        self.assertEqual(normalized["symbol"].tolist(), ["000001.SZ", "300750.SZ"])

    def test_normalize_universe_pit_frame_standardizes_interval_columns(self) -> None:
        raw = pd.DataFrame(
            {
                "symbol": ["000001", "600000"],
                "开始日期": ["2024-01-02", "2024-01-03"],
                "结束日期": ["2024-01-04", None],
            }
        )

        normalized = normalize_universe_pit_frame(raw, fmt="interval")

        self.assertEqual(normalized["symbol"].tolist(), ["000001.SZ", "600000.SH"])
        self.assertEqual(normalized["StartDate"].tolist(), ["2024-01-02", "2024-01-03"])
        self.assertEqual(normalized.loc[0, "EndDate"], "2024-01-04")
        self.assertTrue(pd.isna(normalized.loc[1, "EndDate"]))

    def test_normalize_universe_pit_csv_writes_standard_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "raw.csv"
            out = root / "normalized.csv"
            source.write_text(
                "Date,code\n"
                "2024-01-02,000001\n",
                encoding="utf-8",
            )

            normalized = normalize_universe_pit_csv(source, out, fmt="snapshot")

            written = pd.read_csv(out)

        self.assertEqual(normalized["symbol"].tolist(), ["000001.SZ"])
        self.assertEqual(written["symbol"].tolist(), ["000001.SZ"])


class FundamentalDataTests(unittest.TestCase):
    def test_normalize_fundamentals_long_vendor_frame(self) -> None:
        raw = pd.DataFrame(
            {
                "报告期": ["2024-03-31", "2024-03-31", "bad-date"],
                "股票代码": ["000001", "600000", "300750"],
                "股票简称": ["平安银行", "浦发银行", "宁德时代"],
                "公告日期": ["2024-04-20", "2024-04-30", "2024-04-25"],
                "roe_ttm": ["0.12", "0.09", "0.15"],
                "bp": ["0.65", "0.70", "0.10"],
            }
        )

        normalized = normalize_fundamentals_frame(raw)

        self.assertEqual(normalized["Ticker"].tolist(), ["000001.SZ", "600000.SH"])
        self.assertEqual(normalized["Date"].tolist(), ["2024-03-31", "2024-03-31"])
        self.assertEqual(normalized["AnnounceDate"].tolist(), ["2024-04-20", "2024-04-30"])
        self.assertEqual(list(normalized.columns), ["Date", "Ticker", "AnnounceDate", "roe_ttm", "bp"])
        self.assertAlmostEqual(float(normalized.loc[normalized["Ticker"] == "000001.SZ", "roe_ttm"].iloc[0]), 0.12)

    def test_normalize_fundamentals_can_keep_selected_factor_columns(self) -> None:
        raw = pd.DataFrame(
            {
                "Date": ["2024-03-31"],
                "Ticker": ["000001"],
                "AnnounceDate": ["2024-04-20"],
                "roe_ttm": ["0.12"],
                "bp": ["0.65"],
            }
        )

        normalized = normalize_fundamentals_frame(raw, factor_columns=["bp"])

        self.assertEqual(list(normalized.columns), ["Date", "Ticker", "AnnounceDate", "bp"])
        self.assertAlmostEqual(float(normalized.loc[0, "bp"]), 0.65)

    def test_fundamentals_use_announce_date_not_report_date(self) -> None:
        dates = pd.to_datetime(["2024-04-02", "2024-04-03", "2024-04-04"])
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "fundamentals.csv").write_text(
                "Date,Ticker,AnnounceDate,roe_ttm\n"
                "2024-03-31,000001,2024-04-03,0.12\n",
                encoding="utf-8",
            )
            config = {
                "_project_root": str(root),
                "data": {
                    "fundamentals_file": "fundamentals.csv",
                    "fundamentals_lag_days": 0,
                },
            }

            factors = load_fundamental_factor_frames(config, dates, ["000001.SZ"])

        roe = factors["roe_ttm"]
        self.assertTrue(pd.isna(roe.loc[dates[0], "000001.SZ"]))
        self.assertAlmostEqual(float(roe.loc[dates[1], "000001.SZ"]), 0.12)
        self.assertAlmostEqual(float(roe.loc[dates[2], "000001.SZ"]), 0.12)

    def test_fundamentals_lag_buffer_uses_trading_calendar(self) -> None:
        dates = pd.to_datetime(["2024-04-05", "2024-04-08", "2024-04-09"])
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "fundamentals.csv").write_text(
                "报告期,股票代码,公告日期,roe_ttm\n"
                "2024-03-31,000001,2024-04-06,0.15\n",
                encoding="utf-8",
            )
            config = {
                "_project_root": str(root),
                "data": {
                    "fundamentals_file": "fundamentals.csv",
                    "fundamentals_lag_days": 1,
                },
            }

            factors = load_fundamental_factor_frames(config, dates, ["000001.SZ"])

        roe = factors["roe_ttm"]
        self.assertTrue(pd.isna(roe.loc[dates[0], "000001.SZ"]))
        self.assertTrue(pd.isna(roe.loc[dates[1], "000001.SZ"]))
        self.assertAlmostEqual(float(roe.loc[dates[2], "000001.SZ"]), 0.15)

    def test_normalize_financial_indicator_frame_maps_common_akshare_columns(self) -> None:
        raw = pd.DataFrame(
            {
                "日期": ["2024-03-31", "2024-06-30"],
                "净资产收益率(%)": ["12.5", "13.0"],
                "销售毛利率(%)": ["35.0", "36.0"],
                "总资产增长率(%)": ["8.0", "9.0"],
                "股票简称": ["样例股份", "样例股份"],
            }
        )

        normalized = normalize_financial_indicator_frame(raw, symbol="000001.SZ")

        self.assertEqual(normalized["Ticker"].tolist(), ["000001.SZ", "000001.SZ"])
        self.assertEqual(normalized["Date"].tolist(), ["2024-03-31", "2024-06-30"])
        self.assertAlmostEqual(float(normalized.loc[0, "roe_ttm"]), 0.125)
        self.assertAlmostEqual(float(normalized.loc[0, "gross_margin_ttm"]), 0.35)
        self.assertAlmostEqual(float(normalized.loc[0, "asset_growth"]), 0.08)
        self.assertNotIn("股票简称", normalized.columns)

    def test_normalize_disclosure_reports_parses_period_from_chinese_title(self) -> None:
        raw = pd.DataFrame(
            {
                "代码": ["000001", "000001", "000001"],
                "公告标题": ["平安银行：2024年第一季度报告", "平安银行：2024年半年度报告", "平安银行：董事会公告"],
                "公告时间": ["2024-04-20", "2024-08-20", "2024-08-21"],
            }
        )

        normalized = normalize_disclosure_report_frame(raw)

        self.assertEqual(normalized["Date"].tolist(), ["2024-03-31", "2024-06-30"])
        self.assertEqual(normalized["Ticker"].tolist(), ["000001.SZ", "000001.SZ"])
        self.assertEqual(normalized["AnnounceDate"].tolist(), ["2024-04-20", "2024-08-20"])

    def test_merge_fundamentals_with_announcements_fills_missing_announce_date(self) -> None:
        financials = pd.DataFrame(
            {
                "Date": ["2024-03-31", "2024-06-30"],
                "Ticker": ["000001.SZ", "000001.SZ"],
                "AnnounceDate": [pd.NA, "2024-08-22"],
                "roe_ttm": [0.12, 0.13],
            }
        )
        announcements = pd.DataFrame(
            {
                "Date": ["2024-03-31", "2024-06-30"],
                "Ticker": ["000001.SZ", "000001.SZ"],
                "AnnounceDate": ["2024-04-20", "2024-08-20"],
            }
        )

        merged = merge_fundamentals_with_announcements(financials, announcements)

        self.assertEqual(merged["AnnounceDate"].tolist(), ["2024-04-20", "2024-08-22"])

    def test_normalize_valuation_frame_derives_value_factors(self) -> None:
        raw = pd.DataFrame(
            {
                "trade_date": ["2024-01-02", "2024-01-03"],
                "pe_ttm": ["20.0", "-5.0"],
                "pb": ["2.0", "0.0"],
                "dv_ttm": ["3.0", "4.0"],
                "total_mv": ["100000", "110000"],
            }
        )

        normalized = normalize_valuation_frame(raw, symbol="000001.SZ")

        self.assertEqual(normalized["Ticker"].tolist(), ["000001.SZ", "000001.SZ"])
        self.assertEqual(normalized["Date"].tolist(), ["2024-01-02", "2024-01-03"])
        self.assertEqual(normalized["AnnounceDate"].tolist(), ["2024-01-02", "2024-01-03"])
        self.assertAlmostEqual(float(normalized.loc[0, "earnings_yield"]), 0.05)
        self.assertAlmostEqual(float(normalized.loc[0, "bp"]), 0.5)
        self.assertAlmostEqual(float(normalized.loc[0, "dividend_yield_ttm"]), 0.03)
        self.assertTrue(pd.isna(normalized.loc[1, "earnings_yield"]))
        self.assertTrue(pd.isna(normalized.loc[1, "bp"]))

    def test_normalize_valuation_frame_can_select_only_derived_factors(self) -> None:
        raw = pd.DataFrame(
            {
                "日期": ["2024-01-02"],
                "股票代码": ["600000"],
                "市盈率(TTM)": ["10.0"],
                "市净率": ["1.25"],
            }
        )

        normalized = normalize_valuation_frame(raw, factor_columns=["earnings_yield", "bp"])

        self.assertEqual(list(normalized.columns), ["Date", "Ticker", "AnnounceDate", "bp", "earnings_yield"])
        self.assertAlmostEqual(float(normalized.loc[0, "earnings_yield"]), 0.1)
        self.assertAlmostEqual(float(normalized.loc[0, "bp"]), 0.8)

    def test_merge_fundamentals_and_valuation_keeps_quarterly_and_daily_factors(self) -> None:
        fundamentals = pd.DataFrame(
            {
                "Date": ["2024-03-31"],
                "Ticker": ["000001.SZ"],
                "AnnounceDate": ["2024-04-20"],
                "roe_ttm": ["0.12"],
            }
        )
        valuation = pd.DataFrame(
            {
                "Date": ["2024-04-20"],
                "Ticker": ["000001.SZ"],
                "AnnounceDate": ["2024-04-20"],
                "earnings_yield": ["0.05"],
                "bp": ["0.50"],
            }
        )

        combined = merge_fundamentals_and_valuation(fundamentals, valuation)

        self.assertEqual(len(combined), 2)
        self.assertIn("roe_ttm", combined.columns)
        self.assertIn("earnings_yield", combined.columns)
        self.assertAlmostEqual(float(combined.loc[combined["Date"] == "2024-03-31", "roe_ttm"].iloc[0]), 0.12)
        self.assertAlmostEqual(float(combined.loc[combined["Date"] == "2024-04-20", "earnings_yield"].iloc[0]), 0.05)


class FactorSetComparisonTests(unittest.TestCase):
    def test_factor_set_summary_outputs_train_validation_and_full_periods(self) -> None:
        dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2022-01-03", "2022-01-04"])
        result = {
            "returns": pd.Series([0.01, 0.02, -0.01, 0.03], index=dates),
            "benchmark_returns": pd.Series([0.00, 0.01, 0.00, 0.01], index=dates),
            "weights": pd.DataFrame({"A": [0.0, 0.5, 0.5, 0.5]}, index=dates),
            "buy_turnover": pd.Series([0.0, 0.5, 0.0, 0.0], index=dates),
            "sell_turnover": pd.Series([0.0, 0.0, 0.0, 0.0], index=dates),
            "blocked_buy_turnover": pd.Series([0.0, 0.0, 0.0, 0.0], index=dates),
            "blocked_sell_turnover": pd.Series([0.0, 0.0, 0.0, 0.0], index=dates),
        }
        config = {"factor_weights": {"mom_12_1": 1.0}, "strategy": {"weighting": "optimized", "top_n": 1, "max_weight": 1.0}}
        args = Namespace(train_start="2020-01-01", train_end="2021-12-31", test_start="2022-01-01", test_end=None)

        rows = summarize_run("price", config, {"result": result}, args)

        self.assertEqual([row["period"] for row in rows], ["train", "validation", "full"])
        train, validation, full = rows
        self.assertEqual(train["start"], "2020-01-01")
        self.assertEqual(train["end"], "2020-01-02")
        self.assertEqual(validation["start"], "2022-01-03")
        self.assertEqual(validation["end"], "2022-01-04")
        self.assertNotEqual(train["strategy_total_return"], validation["strategy_total_return"])
        self.assertAlmostEqual(float(full["strategy_avg_gross_exposure"]), 0.375)


class ParameterGridTests(unittest.TestCase):
    def test_parameter_grid_manifest_records_run_shape_and_outputs(self) -> None:
        args = Namespace(
            config="configs/example.yml",
            synthetic=True,
            out_dir="outputs/grid",
            top_k=3,
            train_start="2016-01-01",
            train_end="2021-12-31",
            test_start="2022-01-01",
            test_end=None,
        )
        variants = [{"name": "equal_top10"}, {"name": "optimized_top10"}]
        summary = pd.DataFrame(
            {
                "name": ["equal_top10", "optimized_top10", "optimized_top10"],
                "period": ["validation", "validation", "full"],
            }
        )

        manifest = build_parameter_grid_manifest(
            args=args,
            variants=variants,
            summary=summary,
            summary_path=Path("outputs/grid/summary.csv"),
            output_paths={"top_validation": Path("outputs/grid/top_validation.csv")},
            benchmark_weights_source="configured",
        )

        self.assertEqual(manifest["config"], "configs/example.yml")
        self.assertTrue(manifest["synthetic"])
        self.assertEqual(manifest["variant_count"], 2)
        self.assertEqual(manifest["row_count"], 3)
        self.assertEqual(manifest["periods"], ["full", "validation"])
        self.assertEqual(manifest["variant_names"], ["equal_top10", "optimized_top10"])
        self.assertEqual(manifest["output_files"]["summary"], "outputs\\grid\\summary.csv")
        self.assertEqual(manifest["benchmark_weights_source"], "configured")


class FactorDiagnosticsTests(unittest.TestCase):
    def test_summarize_factor_observations_by_period_splits_train_validation_and_full(self) -> None:
        observations = pd.DataFrame(
            {
                "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2022-01-04", "2022-01-05"]),
                "factor": ["mom", "mom", "mom", "value"],
                "n": [10, 12, 8, 9],
                "rank_ic": [0.2, 0.1, -0.1, 0.3],
                "top_forward_return": [0.05, 0.04, 0.02, 0.06],
                "bottom_forward_return": [0.01, 0.02, 0.03, 0.01],
                "top_bottom_spread": [0.04, 0.02, -0.01, 0.05],
            }
        )

        summary = summarize_factor_observations_by_period(
            observations,
            periods=[
                ("train", "2020-01-01", "2021-12-31"),
                ("validation", "2022-01-01", None),
                ("full", "2020-01-01", None),
            ],
        )

        train = summary.loc[(summary["period"] == "train") & (summary["factor"] == "mom")].iloc[0]
        validation = summary.loc[(summary["period"] == "validation") & (summary["factor"] == "value")].iloc[0]
        full_mom = summary.loc[(summary["period"] == "full") & (summary["factor"] == "mom")].iloc[0]

        self.assertEqual(int(train["observations"]), 2)
        self.assertEqual(int(validation["observations"]), 1)
        self.assertEqual(int(full_mom["observations"]), 3)
        self.assertAlmostEqual(float(train["mean_rank_ic"]), 0.15)
        self.assertAlmostEqual(float(validation["mean_rank_ic"]), 0.3)
        self.assertEqual(train["start"], "2020-01-02")
        self.assertEqual(full_mom["end"], "2022-01-04")

    def test_save_factor_diagnostics_writes_period_summary(self) -> None:
        observations = pd.DataFrame(
            {
                "date": pd.to_datetime(["2020-01-02"]),
                "factor": ["mom"],
                "n": [10],
                "rank_ic": [0.2],
                "top_forward_return": [0.05],
                "bottom_forward_return": [0.01],
                "top_bottom_spread": [0.04],
            }
        )
        summary = pd.DataFrame({"factor": ["mom"], "mean_rank_ic": [0.2]})
        period_summary = pd.DataFrame({"period": ["train"], "factor": ["mom"], "mean_rank_ic": [0.2]})

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = save_factor_diagnostics(observations, summary, Path(tmpdir), period_summary=period_summary)
            self.assertIn("period_summary", paths)
            self.assertTrue(paths["period_summary"].exists())
            saved = pd.read_csv(paths["period_summary"])

        self.assertEqual(saved["period"].tolist(), ["train"])
        self.assertEqual(saved["factor"].tolist(), ["mom"])

    def test_summarize_factor_stability_flags_train_strong_validation_weak(self) -> None:
        period_summary = pd.DataFrame(
            {
                "period": ["train", "validation", "train", "validation"],
                "factor": ["mom", "mom", "value", "value"],
                "observations": [24, 20, 24, 20],
                "avg_n": [100.0, 95.0, 100.0, 95.0],
                "mean_rank_ic": [0.08, -0.03, 0.04, 0.05],
                "median_rank_ic": [0.07, -0.02, 0.03, 0.04],
                "rank_ic_std": [0.10, 0.12, 0.10, 0.10],
                "rank_ic_tstat": [2.1, -0.6, 1.0, 1.2],
                "rank_ic_hit_rate": [0.70, 0.45, 0.58, 0.60],
                "mean_top_bottom_spread": [0.02, -0.01, 0.01, 0.02],
                "median_top_bottom_spread": [0.02, -0.01, 0.01, 0.02],
                "top_bottom_spread_std": [0.04, 0.04, 0.03, 0.03],
                "spread_tstat": [1.8, -0.5, 0.9, 1.1],
                "spread_hit_rate": [0.65, 0.45, 0.55, 0.60],
            }
        )

        stability = summarize_factor_stability(period_summary, min_ic_drop=0.05, min_hit_rate_drop=0.10)
        mom = stability.loc[stability["factor"] == "mom"].iloc[0]
        value = stability.loc[stability["factor"] == "value"].iloc[0]

        self.assertTrue(bool(mom["rank_ic_sign_flip"]))
        self.assertTrue(bool(mom["top_bottom_spread_sign_flip"]))
        self.assertTrue(bool(mom["train_strong_validation_weak"]))
        self.assertTrue(bool(mom["validation_ic_drop"]))
        self.assertGreater(int(mom["risk_score"]), int(value["risk_score"]))
        self.assertFalse(bool(value["rank_ic_sign_flip"]))

    def test_build_factor_diagnostic_tables_returns_top_and_unstable_outputs(self) -> None:
        period_summary = pd.DataFrame(
            {
                "period": ["train", "validation", "full", "train", "validation", "full"],
                "factor": ["mom", "mom", "mom", "value", "value", "value"],
                "start": ["2020-01-01"] * 6,
                "end": ["2022-01-31"] * 6,
                "observations": [24, 20, 44, 24, 20, 44],
                "avg_n": [100.0] * 6,
                "mean_rank_ic": [0.08, -0.03, 0.03, 0.04, 0.05, 0.045],
                "median_rank_ic": [0.07, -0.02, 0.03, 0.03, 0.04, 0.04],
                "rank_ic_std": [0.10] * 6,
                "rank_ic_tstat": [2.1, -0.6, 1.1, 1.0, 1.2, 1.5],
                "rank_ic_hit_rate": [0.70, 0.45, 0.58, 0.58, 0.60, 0.59],
                "mean_top_bottom_spread": [0.02, -0.01, 0.01, 0.01, 0.02, 0.015],
                "median_top_bottom_spread": [0.02, -0.01, 0.01, 0.01, 0.02, 0.015],
                "top_bottom_spread_std": [0.04] * 6,
                "spread_tstat": [1.8, -0.5, 0.9, 0.9, 1.1, 1.2],
                "spread_hit_rate": [0.65, 0.45, 0.55, 0.55, 0.60, 0.58],
            }
        )

        tables = build_factor_diagnostic_tables(period_summary, top_k=1)

        self.assertEqual(tables["top_validation"]["factor"].tolist(), ["value"])
        self.assertEqual(tables["top_train"]["factor"].tolist(), ["mom"])
        self.assertEqual(tables["unstable_factors"]["factor"].iloc[0], "mom")

    def test_save_factor_diagnostics_writes_diagnostic_tables(self) -> None:
        observations = pd.DataFrame({"date": pd.to_datetime(["2020-01-02"]), "factor": ["mom"], "n": [10]})
        summary = pd.DataFrame({"factor": ["mom"], "mean_rank_ic": [0.2]})
        diagnostic_tables = {"top_validation": pd.DataFrame({"factor": ["mom"], "mean_rank_ic": [0.2]})}

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = save_factor_diagnostics(observations, summary, Path(tmpdir), diagnostic_tables=diagnostic_tables)
            self.assertIn("top_validation", paths)
            saved = pd.read_csv(paths["top_validation"])

        self.assertEqual(saved["factor"].tolist(), ["mom"])


class UniverseComparisonTests(unittest.TestCase):
    def test_universe_variants_include_static_union_and_pit_aware_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "pit.csv").write_text(
                "symbol,StartDate,EndDate\n"
                "600000,2024-01-02,\n",
                encoding="utf-8",
            )
            config = {
                "_project_root": str(root),
                "universe": {
                    "file": None,
                    "tickers": ["000001.SZ"],
                    "symbol_column": "symbol",
                    "pit_file": "pit.csv",
                    "pit_format": "interval",
                },
            }

            variants = build_universe_variants(config)

        self.assertEqual([variant["name"] for variant in variants], ["current_static", "union_static", "pit_aware"])
        self.assertIsNone(variants[0]["config"]["universe"]["pit_file"])
        self.assertEqual(variants[1]["config"]["universe"]["tickers"], ["000001.SZ", "600000.SH"])
        self.assertIsNone(variants[1]["config"]["universe"]["pit_file"])
        self.assertEqual(variants[2]["config"]["universe"]["pit_file"], "pit.csv")

    def test_universe_variants_without_pit_file_only_include_current_static(self) -> None:
        config = {"_project_root": str(PROJECT_ROOT), "universe": {"file": None, "tickers": ["000001.SZ"], "pit_file": None}}

        variants = build_universe_variants(config)

        self.assertEqual([variant["name"] for variant in variants], ["current_static"])

    def test_universe_comparison_adds_deltas_against_current_static_by_period(self) -> None:
        summary = pd.DataFrame(
            [
                {"variant": "current_static", "period": "train", "strategy_cagr": 0.10, "avg_eligible_names": 100.0},
                {"variant": "pit_aware", "period": "train", "strategy_cagr": 0.07, "avg_eligible_names": 80.0},
                {"variant": "current_static", "period": "full", "strategy_cagr": 0.20, "avg_eligible_names": 120.0},
                {"variant": "pit_aware", "period": "full", "strategy_cagr": 0.11, "avg_eligible_names": 90.0},
            ]
        )

        with_deltas = add_deltas(summary, baseline_name="current_static")

        train_pit = with_deltas.loc[(with_deltas["variant"] == "pit_aware") & (with_deltas["period"] == "train")].iloc[0]
        full_pit = with_deltas.loc[(with_deltas["variant"] == "pit_aware") & (with_deltas["period"] == "full")].iloc[0]
        self.assertAlmostEqual(float(train_pit["strategy_cagr_delta_vs_current_static"]), -0.03)
        self.assertAlmostEqual(float(train_pit["avg_eligible_names_delta_vs_current_static"]), -20.0)
        self.assertAlmostEqual(float(full_pit["strategy_cagr_delta_vs_current_static"]), -0.09)
        self.assertAlmostEqual(float(full_pit["avg_eligible_names_delta_vs_current_static"]), -30.0)


class DataAuditTests(unittest.TestCase):
    def test_audit_price_coverage_reports_missing_files_and_coverage_ratio(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            price_dir = Path(tmpdir) / "prices"
            price_dir.mkdir()
            (price_dir / "000300.SH.csv").write_text(
                "Date,Open,High,Low,Close,Volume,Amount\n"
                "2024-01-02,100,100,100,100,1,100\n"
                "2024-01-03,101,101,101,101,1,101\n"
                "2024-01-04,102,102,102,102,1,102\n",
                encoding="utf-8",
            )
            (price_dir / "000001.SZ.csv").write_text(
                "Date,Open,High,Low,Close,Volume,Amount\n"
                "2024-01-02,10,10,10,10,1,10\n"
                "2024-01-04,11,11,11,11,0,0\n",
                encoding="utf-8",
            )

            summary, detail, reference_dates = audit_price_coverage(
                price_dir=price_dir,
                symbols=["000300.SH", "000001.SZ", "600000.SH"],
                reference_symbol="000300.SH",
            )

        self.assertEqual(summary["expected_symbols"], 3)
        self.assertEqual(summary["price_files_found"], 2)
        self.assertEqual(summary["price_files_missing"], 1)
        self.assertEqual(summary["reference_date_count"], 3)
        self.assertEqual(len(reference_dates), 3)
        self.assertAlmostEqual(
            float(detail.loc[detail["symbol"] == "000001.SZ", "coverage_ratio"].iloc[0]),
            2 / 3,
        )
        self.assertEqual(int(detail.loc[detail["symbol"] == "000001.SZ", "missing_dates"].iloc[0]), 1)
        self.assertEqual(int(detail.loc[detail["symbol"] == "000001.SZ", "zero_volume_days"].iloc[0]), 1)
        self.assertFalse(bool(detail.loc[detail["symbol"] == "600000.SH", "file_exists"].iloc[0]))

    def test_audit_daily_status_coverage_reports_basic_overview(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            status_path = Path(tmpdir) / "daily_status.csv"
            status_path.write_text(
                "Date,code,Paused\n"
                "2024-01-02,000001,1\n"
                "2024-01-03,600000,1\n",
                encoding="utf-8",
            )

            summary = audit_daily_status_coverage(
                status_path,
                expected_symbols=["000001.SZ", "600000.SH", "300750.SZ"],
                reference_dates=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            )

        self.assertEqual(summary["status_rows"], 2)
        self.assertEqual(summary["status_unique_dates"], 2)
        self.assertEqual(summary["status_unique_symbols"], 2)
        self.assertAlmostEqual(float(summary["status_symbol_overlap_ratio"]), 2 / 3)
        self.assertAlmostEqual(float(summary["status_date_overlap_ratio"]), 2 / 3)

    def test_audit_fundamentals_file_reports_announce_and_factor_quality(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "fundamentals.csv"
            path.write_text(
                "Date,Ticker,AnnounceDate,roe_ttm,bp,text_only\n"
                "2024-03-31,000001,2024-04-20,0.12,0.80,A\n"
                "2024-03-31,600000,,0.10,,B\n"
                "2024-03-31,300750,2024-03-01,,0.50,C\n"
                "bad-date,000001,2024-04-20,0.13,0.70,D\n"
                "2024-03-31,,2024-04-20,0.20,0.60,E\n",
                encoding="utf-8",
            )

            summary, factors, symbols = audit_fundamentals_file(
                path,
                data_config={
                    "fundamentals_date_column": "Date",
                    "fundamentals_ticker_column": "Ticker",
                    "fundamentals_announce_date_column": "AnnounceDate",
                },
                expected_symbols=["000001.SZ", "600000.SH", "300750.SZ", "000002.SZ"],
                factor_weights={"roe_ttm": 0.3, "bp": 0.2, "missing_quality": 0.1, "mom_12_1": 0.4},
            )

        self.assertEqual(summary["rows"], 5)
        self.assertEqual(summary["valid_rows"], 3)
        self.assertEqual(summary["invalid_report_date_rows"], 1)
        self.assertEqual(summary["invalid_ticker_rows"], 1)
        self.assertEqual(summary["rows_missing_announce_date"], 1)
        self.assertEqual(summary["rows_using_report_date_fallback"], 1)
        self.assertEqual(summary["announce_before_report_date_rows"], 1)
        self.assertEqual(summary["numeric_factor_columns"], 2)
        self.assertEqual(summary["configured_fundamental_factors"], 3)
        self.assertEqual(summary["configured_fundamental_factors_missing"], 1)
        self.assertEqual(summary["missing_configured_fundamental_factor_names"], "missing_quality")
        self.assertAlmostEqual(float(summary["expected_symbol_overlap_ratio"]), 3 / 4)
        self.assertAlmostEqual(float(factors.loc[factors["factor"] == "bp", "row_coverage_ratio"].iloc[0]), 2 / 3)
        self.assertAlmostEqual(float(factors.loc[factors["factor"] == "roe_ttm", "configured_weight"].iloc[0]), 0.3)
        self.assertEqual(int(symbols.loc[symbols["symbol"] == "600000.SH", "missing_announce_rows"].iloc[0]), 1)

    def test_audit_eligibility_funnel_reports_filter_counts(self) -> None:
        dates = pd.bdate_range("2024-01-02", periods=45)
        columns = pd.Index(["000001.SZ", "600000.SH", "000300.SH"])
        close = pd.DataFrame({"000001.SZ": 10.0, "600000.SH": 1.0, "000300.SH": 100.0}, index=dates)
        market_data = MarketData(
            open=close.copy(),
            high=close.copy(),
            low=close.copy(),
            close=close,
            volume=pd.DataFrame(1000.0, index=dates, columns=columns),
            amount=pd.DataFrame(10000.0, index=dates, columns=columns),
            pre_close=close.shift(1).fillna(close),
            limit_up=pd.DataFrame(pd.NA, index=dates, columns=columns),
            limit_down=pd.DataFrame(pd.NA, index=dates, columns=columns),
            is_st=pd.DataFrame(False, index=dates, columns=columns),
            paused=pd.DataFrame(False, index=dates, columns=columns),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "pit.csv").write_text(
                "symbol,StartDate,EndDate\n"
                "000001,2024-01-02,\n",
                encoding="utf-8",
            )
            config = {
                "_project_root": str(root),
                "universe": {
                    "pit_file": "pit.csv",
                    "pit_format": "interval",
                    "symbol_column": "symbol",
                    "pit_start_column": "StartDate",
                    "pit_end_column": "EndDate",
                },
                "strategy": {
                    "benchmark": "000300.SH",
                    "min_price": 2.0,
                    "min_history_days": 1,
                    "min_amount_percentile": 0.0,
                    "limit_up_pct": 0.10,
                    "limit_down_pct": 0.10,
                    "limit_pct_by_board": {},
                    "limit_pct_effective_dates": {},
                    "limit_buffer": 0.003,
                    "exclude_symbols": [],
                },
            }

            summary, daily = audit_eligibility_funnel(market_data, config)

        latest = daily.iloc[-1]
        self.assertEqual(summary["universe_symbols"], 3)
        self.assertEqual(int(latest["price_ok"]), 2)
        self.assertEqual(int(latest["history_ok"]), 3)
        self.assertEqual(int(latest["amount_ok"]), 3)
        self.assertEqual(int(latest["pit_member"]), 1)
        self.assertEqual(int(latest["excluded"]), 1)
        self.assertEqual(int(latest["eligible"]), 1)
        self.assertEqual(summary["latest_eligible"], 1)

    def test_audit_factor_coverage_reports_missing_and_partial_factors(self) -> None:
        dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
        columns = pd.Index(["000001.SZ", "600000.SH", "300750.SZ"])
        eligible = pd.DataFrame(
            {
                "000001.SZ": [True, True],
                "600000.SH": [True, True],
                "300750.SZ": [False, True],
            },
            index=dates,
        )
        factor_frames = {
            "mom": pd.DataFrame(
                {
                    "000001.SZ": [1.0, 1.1],
                    "600000.SH": [2.0, pd.NA],
                    "300750.SZ": [3.0, 3.1],
                },
                index=dates,
            ),
            "value": pd.DataFrame(
                {
                    "000001.SZ": [pd.NA, 0.5],
                    "600000.SH": [0.7, 0.8],
                    "300750.SZ": [0.9, 1.0],
                },
                index=dates,
            ),
        }

        summary, factors, daily = audit_factor_coverage(
            factor_frames=factor_frames,
            factor_weights={"mom": 0.6, "value": 0.4, "missing_quality": 0.2, "zero_weight": 0.0},
            eligible=eligible,
        )

        self.assertEqual(summary["configured_factors"], 3)
        self.assertEqual(summary["available_factors"], 2)
        self.assertEqual(summary["missing_factors"], 1)
        self.assertEqual(summary["missing_factor_names"], "missing_quality")
        self.assertEqual(summary["candidate_observations"], 5)
        self.assertAlmostEqual(float(factors.loc[factors["factor"] == "mom", "coverage_ratio"].iloc[0]), 4 / 5)
        self.assertEqual(factors.loc[factors["factor"] == "missing_quality", "status"].iloc[0], "missing")
        self.assertEqual(int(daily.loc[daily["Date"] == "2024-01-02", "scored_symbols"].iloc[0]), 2)
        self.assertEqual(int(daily.loc[daily["Date"] == "2024-01-03", "complete_factor_symbols"].iloc[0]), 2)
        self.assertEqual(int(daily.loc[daily["Date"] == "2024-01-03", "zero_usable_factor_symbols"].iloc[0]), 0)


class ResearchAuditRunnerTests(unittest.TestCase):
    def make_args(self, **overrides) -> Namespace:
        values = {
            "config": "configs/a_share_multifactor.example.yml",
            "synthetic": False,
            "out_dir": "outputs/research_audit_test",
            "continue_on_error": False,
            "skip_data_audit": False,
            "skip_eligibility_audit": False,
            "skip_fundamentals_audit": False,
            "skip_factor_coverage_audit": False,
            "skip_factor_diagnostics": False,
            "horizon_days": 21,
            "quantile": 0.20,
            "train_start": "2016-01-01",
            "train_end": "2021-12-31",
            "test_start": "2022-01-01",
            "test_end": None,
            "top_k": 5,
            "min_ic_drop": 0.05,
            "min_hit_rate_drop": 0.10,
            "min_validation_observations": 12,
        }
        values.update(overrides)
        return Namespace(**values)

    def test_research_audit_skips_csv_data_audit_for_synthetic(self) -> None:
        config = {
            "_project_root": str(PROJECT_ROOT),
            "data": {"fundamentals_file": "data/fundamentals/missing.csv"},
            "factor_weights": {"mom_12_1": 0.2},
        }

        steps = build_audit_steps(self.make_args(synthetic=True), config)
        by_name = {step.name: step for step in steps}

        self.assertIn("synthetic data", str(by_name["data_audit"].skip_reason))
        self.assertIn("--synthetic", by_name["eligibility_audit"].command)
        self.assertIn("--synthetic", by_name["factor_coverage_audit"].command)
        self.assertIn("--synthetic", by_name["factor_diagnostics"].command)
        self.assertIn("--top-k", by_name["factor_diagnostics"].command)
        self.assertIn("5", by_name["factor_diagnostics"].command)
        self.assertIn("no non-price factors", str(by_name["fundamentals_audit"].skip_reason))

    def test_research_audit_runs_fundamentals_when_configured_file_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fundamentals_path = root / "fundamentals.csv"
            fundamentals_path.write_text(
                "Date,Ticker,AnnounceDate,roe_ttm\n"
                "2024-03-31,000001,2024-04-20,0.12\n",
                encoding="utf-8",
            )
            config = {
                "_project_root": str(root),
                "data": {"fundamentals_file": "fundamentals.csv"},
                "factor_weights": {"mom_12_1": 0.2, "roe_ttm": 0.1},
            }

            steps = build_audit_steps(self.make_args(), config)
            by_name = {step.name: step for step in steps}

        self.assertTrue(has_configured_fundamental_factors(config))
        self.assertIsNone(by_name["fundamentals_audit"].skip_reason)
        self.assertIn("run_fundamentals_audit.py", " ".join(by_name["fundamentals_audit"].command))

    def test_research_audit_summary_flags_key_risks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "eligibility_audit").mkdir()
            (root / "fundamentals_audit").mkdir()
            (root / "factor_coverage_audit").mkdir()
            (root / "factor_diagnostics").mkdir()
            (root / "eligibility_audit" / "summary.csv").write_text(
                "latest_eligible,avg_eligible,min_eligible\n"
                "8,12,0\n",
                encoding="utf-8",
            )
            (root / "fundamentals_audit" / "summary.csv").write_text(
                "announce_column_present,missing_announce_date_ratio,configured_fundamental_factors_missing,missing_configured_fundamental_factor_names,expected_symbol_overlap_ratio\n"
                "True,0.02,1,accruals,0.75\n",
                encoding="utf-8",
            )
            (root / "factor_coverage_audit" / "summary.csv").write_text(
                "missing_factors,missing_factor_names,avg_factor_coverage_ratio,min_factor_coverage_ratio,worst_factor,latest_scored_symbols\n"
                "1,quality,0.70,0.30,bp,9\n",
                encoding="utf-8",
            )
            (root / "factor_diagnostics" / "factor_summary.csv").write_text(
                "factor,observations\n"
                "mom,10\n",
                encoding="utf-8",
            )
            (root / "factor_diagnostics" / "unstable_factors.csv").write_text(
                "factor,risk_score\n"
                "mom,4\n"
                "value,1\n",
                encoding="utf-8",
            )
            records = [
                {"step": "eligibility_audit", "status": "passed", "returncode": 0},
                {"step": "fundamentals_audit", "status": "passed", "returncode": 0},
                {"step": "factor_coverage_audit", "status": "passed", "returncode": 0},
                {"step": "factor_diagnostics", "status": "passed", "returncode": 0},
            ]
            config = {"strategy": {"top_n": 10}}

            summary = build_research_audit_summary(records, root, config)
            report = render_research_audit_report(summary)

        latest = summary.loc[summary["check"] == "latest eligible names"].iloc[0]
        missing_factors = summary.loc[summary["check"] == "missing configured factors"].iloc[0]
        high_risk = summary.loc[summary["check"] == "high-risk unstable factors"].iloc[0]
        overlap = summary.loc[summary["check"] == "expected symbol overlap"].iloc[0]
        self.assertEqual(latest["status"], "fail")
        self.assertEqual(missing_factors["status"], "fail")
        self.assertEqual(high_risk["status"], "warn")
        self.assertEqual(overlap["status"], "fail")
        self.assertEqual(int(summary.iloc[0]["severity"]), 3)
        self.assertIn("Suggested Next Actions", report)
        self.assertIn("Real Data Onboarding Checklist", report)
        self.assertIn("factor_coverage / missing configured factors", report)

    def test_research_audit_thresholds_can_be_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "eligibility_audit").mkdir()
            (root / "factor_coverage_audit").mkdir()
            (root / "factor_diagnostics").mkdir()
            (root / "eligibility_audit" / "summary.csv").write_text(
                "latest_eligible,avg_eligible,min_eligible\n"
                "8,8,1\n",
                encoding="utf-8",
            )
            (root / "factor_coverage_audit" / "summary.csv").write_text(
                "missing_factors,missing_factor_names,avg_factor_coverage_ratio,min_factor_coverage_ratio,worst_factor,latest_scored_symbols\n"
                "0,,0.55,0.35,bp,8\n",
                encoding="utf-8",
            )
            (root / "factor_diagnostics" / "factor_summary.csv").write_text(
                "factor,observations\n"
                "mom,10\n",
                encoding="utf-8",
            )
            (root / "factor_diagnostics" / "unstable_factors.csv").write_text(
                "factor,risk_score\n"
                "mom,4\n",
                encoding="utf-8",
            )
            records = [
                {"step": "eligibility_audit", "status": "passed", "returncode": 0},
                {"step": "factor_coverage_audit", "status": "passed", "returncode": 0},
                {"step": "factor_diagnostics", "status": "passed", "returncode": 0},
            ]
            config = {
                "strategy": {"top_n": 10},
                "research_audit": {
                    "thresholds": {
                        "min_latest_eligible_names": 8,
                        "min_average_eligible_names": 8,
                        "min_latest_scored_names": 8,
                        "factor_coverage_avg_warn": 0.50,
                        "factor_coverage_avg_fail": 0.30,
                        "factor_coverage_min_warn": 0.30,
                        "factor_coverage_min_fail": 0.20,
                        "max_high_risk_unstable_factors": 1,
                    }
                },
            }

            summary = build_research_audit_summary(records, root, config)

        latest = summary.loc[summary["check"] == "latest eligible names"].iloc[0]
        avg_factor = summary.loc[summary["check"] == "average factor coverage"].iloc[0]
        min_factor = summary.loc[summary["check"] == "minimum factor coverage"].iloc[0]
        high_risk = summary.loc[summary["check"] == "high-risk unstable factors"].iloc[0]
        self.assertEqual(latest["status"], "pass")
        self.assertEqual(avg_factor["status"], "pass")
        self.assertEqual(min_factor["status"], "pass")
        self.assertEqual(high_risk["status"], "pass")


class ExperimentSummaryTests(unittest.TestCase):
    def test_parse_experiment_specs_accepts_named_paths(self) -> None:
        specs = parse_experiment_specs(["baseline=outputs/latest", "walk=outputs/walk_forward"])

        self.assertEqual(specs[0][0], "baseline")
        self.assertEqual(specs[0][1], PROJECT_ROOT / "outputs" / "latest")
        self.assertEqual(specs[1][0], "walk")

    def test_parse_experiment_specs_scans_attribution_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            attribution = root / "attribution"
            attribution.mkdir()
            (attribution / "relative_style_summary.csv").write_text(
                "Date,total_contribution\n"
                "mom_12_1,0.10\n",
                encoding="utf-8",
            )

            specs = parse_experiment_specs([], scan_dir=root)

        self.assertEqual(specs, [("attribution", attribution)])

    def test_parse_experiment_specs_scans_research_audit_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            audit = root / "audit"
            audit.mkdir()
            (audit / "research_audit_summary.csv").write_text(
                "area,check,status,severity,value,threshold,detail\n"
                "eligibility,latest eligible names,fail,3,16,>= 20,Too few names\n",
                encoding="utf-8",
            )

            specs = parse_experiment_specs([], scan_dir=root)

        self.assertEqual(specs, [("audit", audit)])

    def test_summarize_experiments_flattens_backtest_walk_forward_and_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backtest = root / "backtest"
            walk = root / "walk"
            diagnostics = root / "diagnostics"
            backtest.mkdir()
            walk.mkdir()
            diagnostics.mkdir()
            (backtest / "metrics.csv").write_text(
                "sleeve,metric,value\n"
                "strategy,cagr,0.10\n"
                "strategy,sharpe,1.20\n"
                "relative,information_ratio,0.50\n",
                encoding="utf-8",
            )
            (walk / "summary.csv").write_text(
                "period,strategy_cagr,strategy_sharpe,relative_information_ratio\n"
                "train,0.20,1.40,0.70\n"
                "validation,0.05,0.80,0.30\n"
                "full,0.12,1.10,0.45\n",
                encoding="utf-8",
            )
            (diagnostics / "factor_summary.csv").write_text(
                "factor,observations,mean_rank_ic,rank_ic_tstat,rank_ic_hit_rate,mean_top_bottom_spread,spread_tstat\n"
                "mom,10,0.05,2.0,0.60,0.01,1.5\n",
                encoding="utf-8",
            )
            (diagnostics / "top_validation.csv").write_text(
                "period,factor,mean_rank_ic,rank_ic_tstat,rank_ic_hit_rate,mean_top_bottom_spread,spread_tstat\n"
                "validation,value,0.08,2.5,0.70,0.02,2.0\n",
                encoding="utf-8",
            )
            (diagnostics / "unstable_factors.csv").write_text(
                "factor,risk_score\n"
                "mom,4\n"
                "value,1\n",
                encoding="utf-8",
            )

            summary = summarize_experiments(
                [
                    ("backtest", backtest),
                    ("walk", walk),
                    ("diagnostics", diagnostics),
                ]
            )
            report = render_experiment_report(summary, summary)

        by_name = {row["experiment"]: row for _, row in summary.iterrows()}
        self.assertAlmostEqual(float(by_name["backtest"]["strategy_cagr"]), 0.10)
        self.assertAlmostEqual(float(by_name["walk"]["validation_relative_information_ratio"]), 0.30)
        self.assertEqual(by_name["diagnostics"]["source_type"], "factor_diagnostics")
        self.assertEqual(by_name["diagnostics"]["best_factor"], "mom")
        self.assertEqual(by_name["diagnostics"]["best_validation_factor"], "value")
        self.assertEqual(int(by_name["diagnostics"]["high_risk_unstable_factor_count"]), 1)
        self.assertIn("A-Share Experiment Summary", report)
        self.assertIn("Top Experiments", report)

    def test_summarize_experiments_expands_factor_set_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            factor_sets = root / "factor_sets"
            factor_sets.mkdir()
            (factor_sets / "summary.csv").write_text(
                "factor_set,period,strategy_cagr,strategy_sharpe,relative_information_ratio\n"
                "price,validation,0.06,0.80,0.30\n"
                "all,validation,0.08,1.00,0.45\n"
                "price,full,0.05,0.70,0.20\n",
                encoding="utf-8",
            )

            summary = summarize_experiments([("sets", factor_sets)])

        self.assertEqual(len(summary), 3)
        self.assertIn("sets:all:validation", summary["experiment"].tolist())
        all_row = summary.loc[summary["experiment"] == "sets:all:validation"].iloc[0]
        self.assertEqual(all_row["source_type"], "factor_set_comparison")
        self.assertAlmostEqual(float(all_row["relative_information_ratio"]), 0.45)

    def test_summarize_experiments_expands_parameter_grid_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            grid = root / "grid"
            grid.mkdir()
            (grid / "summary.csv").write_text(
                "name,period,weighting,turnover_buffer,max_turnover,top_n,max_weight,constraints_enabled,"
                "industry_max_weight,board_max_weight,style_exposure_limits,strategy_sharpe,relative_information_ratio\n"
                "equal_top10,validation,equal,0.0,,10,0.10,False,,,none,0.80,0.30\n"
                "optimized_top10,validation,optimized,0.15,0.40,10,0.10,True,0.40,0.80,mom_12_1=0.8,1.10,0.50\n"
                "optimized_top10,full,optimized,0.15,0.40,10,0.10,True,0.40,0.80,mom_12_1=0.8,1.00,0.45\n",
                encoding="utf-8",
            )
            (grid / "manifest.json").write_text(
                json.dumps(
                    {
                        "synthetic": True,
                        "variant_count": 2,
                        "row_count": 3,
                        "periods": ["full", "validation"],
                        "top_k": 5,
                        "benchmark_weights_source": "configured",
                        "output_files": {"summary": "summary.csv", "top_validation": "top_validation.csv"},
                    }
                ),
                encoding="utf-8",
            )

            summary = summarize_experiments([("grid", grid)])
            report = render_experiment_report(summary, summary)

        self.assertEqual(len(summary), 3)
        self.assertIn("grid:optimized_top10:validation", summary["experiment"].tolist())
        validation = summary.loc[summary["experiment"] == "grid:optimized_top10:validation"].iloc[0]
        self.assertEqual(validation["source_type"], "parameter_grid")
        self.assertEqual(validation["variant"], "optimized_top10")
        self.assertEqual(validation["period"], "validation")
        self.assertEqual(validation["weighting"], "optimized")
        self.assertEqual(int(validation["top_n"]), 10)
        self.assertAlmostEqual(float(validation["relative_information_ratio"]), 0.50)
        self.assertEqual(int(validation["grid_variant_count"]), 2)
        self.assertEqual(int(validation["grid_row_count"]), 3)
        self.assertEqual(validation["grid_periods"], "full;validation")
        self.assertEqual(int(validation["grid_top_k"]), 5)
        self.assertTrue(bool(validation["grid_synthetic"]))
        self.assertEqual(validation["grid_benchmark_weights_source"], "configured")
        self.assertEqual(int(validation["grid_output_file_count"]), 2)
        self.assertIn("variant", report)

    def test_summarize_experiments_expands_universe_comparison_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            comparison = root / "universe"
            comparison.mkdir()
            (comparison / "summary.csv").write_text(
                "variant,period,description,loaded_symbols,avg_eligible_names,avg_target_names,avg_actual_names,"
                "strategy_cagr,strategy_sharpe,relative_information_ratio,"
                "avg_eligible_names_delta_vs_current_static,strategy_cagr_delta_vs_current_static\n"
                "current_static,validation,Current static universe,20,15,10,9,0.05,0.80,0.30,0.0,0.0\n"
                "pit_aware,validation,PIT-aware universe,35,18,10,9,0.07,1.00,0.45,3.0,0.02\n"
                "pit_aware,full,PIT-aware universe,35,16,10,9,0.06,0.90,0.40,2.0,0.01\n",
                encoding="utf-8",
            )

            summary = summarize_experiments([("universe", comparison)])
            report = render_experiment_report(summary, summary)

        self.assertEqual(len(summary), 3)
        self.assertIn("universe:pit_aware:validation", summary["experiment"].tolist())
        validation = summary.loc[summary["experiment"] == "universe:pit_aware:validation"].iloc[0]
        self.assertEqual(validation["source_type"], "universe_comparison")
        self.assertEqual(validation["variant"], "pit_aware")
        self.assertEqual(validation["period"], "validation")
        self.assertEqual(int(validation["loaded_symbols"]), 35)
        self.assertAlmostEqual(float(validation["avg_eligible_names_delta_vs_current_static"]), 3.0)
        self.assertAlmostEqual(float(validation["strategy_cagr_delta_vs_current_static"]), 0.02)
        self.assertIn("loaded_symbols", report)

    def test_summarize_experiments_reads_research_audit_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            audit = root / "audit"
            audit.mkdir()
            diagnostics = audit / "factor_diagnostics"
            diagnostics.mkdir()
            (diagnostics / "factor_summary.csv").write_text(
                "factor,observations,mean_rank_ic\n"
                "mom,10,0.05\n",
                encoding="utf-8",
            )
            (audit / "research_audit_summary.csv").write_text(
                "area,check,status,severity,value,threshold,detail\n"
                "eligibility,latest eligible names,fail,3,16,>= 20,Too few names\n"
                "factor_coverage,average factor coverage,warn,2,0.75,>= 0.80,Sparse factor coverage\n"
                "workflow,eligibility audit completed,pass,0,passed,returncode == 0,\n"
                "workflow,data audit skipped,info,1,skipped,,Synthetic skip\n",
                encoding="utf-8",
            )
            (audit / "manifest.csv").write_text(
                "step,status,reason,command,out_dir,returncode,elapsed_seconds,stdout_file,stderr_file\n"
                "data_audit,skipped,synthetic skip,,out/data,,,,\n"
                "eligibility_audit,passed,,python eligibility,out/eligibility,0,2.5,stdout.txt,stderr.txt\n"
                "factor_coverage_audit,failed,,python coverage,out/coverage,1,3.0,stdout.txt,stderr.txt\n",
                encoding="utf-8",
            )

            summary = summarize_experiments([("audit", audit)])
            report = render_experiment_report(summary, summary)

        row = summary.iloc[0]
        self.assertEqual(row["source_type"], "research_audit")
        self.assertEqual(int(row["audit_fail_count"]), 1)
        self.assertEqual(int(row["audit_warn_count"]), 1)
        self.assertEqual(int(row["audit_pass_count"]), 1)
        self.assertEqual(int(row["audit_info_count"]), 1)
        self.assertEqual(int(row["audit_check_count"]), 4)
        self.assertAlmostEqual(float(row["audit_max_severity"]), 3.0)
        self.assertEqual(row["audit_top_status"], "fail")
        self.assertEqual(row["audit_top_area"], "eligibility")
        self.assertEqual(row["audit_top_check"], "latest eligible names")
        self.assertEqual(int(row["audit_step_count"]), 3)
        self.assertEqual(int(row["audit_step_passed_count"]), 1)
        self.assertEqual(int(row["audit_step_failed_count"]), 1)
        self.assertEqual(int(row["audit_step_skipped_count"]), 1)
        self.assertEqual(row["audit_failed_steps"], "factor_coverage_audit")
        self.assertEqual(row["audit_skipped_steps"], "data_audit")
        self.assertAlmostEqual(float(row["audit_total_elapsed_seconds"]), 5.5)
        self.assertAlmostEqual(float(row["audit_max_step_elapsed_seconds"]), 3.0)
        self.assertIn("audit_fail_count", report)

    def test_summarize_experiments_reads_attribution_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            attribution = root / "attribution"
            attribution.mkdir()
            (attribution / "style_contribution_summary.csv").write_text(
                "Date,total_contribution,average_exposure\n"
                "mom_12_1,0.10,0.20\n",
                encoding="utf-8",
            )
            (attribution / "relative_style_summary.csv").write_text(
                "Date,total_contribution,average_active_exposure\n"
                "trend_120,0.30,-0.40\n",
                encoding="utf-8",
            )
            (attribution / "relative_style_residual_contribution_summary.csv").write_text(
                "symbol,name,industry,board,total_contribution,latest_contribution\n"
                "600519.SH,Kweichow Moutai,Food & Beverage,Main,0.04,0.002\n",
                encoding="utf-8",
            )
            (attribution / "relative_style_daily_model_attribution.csv").write_text(
                "Date,actual_active_return,attributed_active_return,attribution_gap\n"
                "2024-01-01,0.01,0.01,0.0\n"
                "2024-01-02,0.02,0.019,0.001\n",
                encoding="utf-8",
            )
            (attribution / "model_reconciliation_summary.csv").write_text(
                "model,observations,max_abs_attribution_gap,mean_abs_attribution_gap,"
                "latest_attribution_gap,latest_actual_return,latest_attributed_return\n"
                "style,2,0.002,0.001,0.002,0.030,0.028\n"
                "relative_style,2,0.001,0.0005,0.001,0.020,0.019\n",
                encoding="utf-8",
            )

            summary = summarize_experiments([("attrib", attribution)])

        row = summary.iloc[0]
        self.assertEqual(row["source_type"], "attribution")
        self.assertEqual(row["style_top_factor"], "mom_12_1")
        self.assertEqual(row["relative_style_top_factor"], "trend_120")
        self.assertEqual(row["relative_style_residual_top_symbol"], "600519.SH")
        self.assertEqual(row["relative_style_residual_top_name"], "Kweichow Moutai")
        self.assertEqual(row["relative_style_residual_top_industry"], "Food & Beverage")
        self.assertEqual(row["relative_style_residual_top_board"], "Main")
        self.assertAlmostEqual(float(row["relative_style_residual_total_contribution"]), 0.04)
        self.assertAlmostEqual(float(row["relative_style_max_abs_attribution_gap"]), 0.001)
        self.assertAlmostEqual(float(row["relative_style_latest_actual_active_return"]), 0.02)
        self.assertAlmostEqual(float(row["style_max_abs_attribution_gap"]), 0.002)
        self.assertAlmostEqual(float(row["style_latest_attributed_return"]), 0.028)
        self.assertAlmostEqual(float(row["relative_style_latest_attributed_return"]), 0.019)
        self.assertEqual(int(row["attribution_output_count"]), 5)

    def test_parse_experiment_specs_detects_reconciliation_summary_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            attribution = root / "reconciliation"
            attribution.mkdir()
            (attribution / "model_reconciliation_summary.csv").write_text(
                "model,observations,max_abs_attribution_gap,mean_abs_attribution_gap,"
                "latest_attribution_gap,latest_actual_return,latest_attributed_return\n"
                "style,2,0.002,0.001,0.002,0.030,0.028\n",
                encoding="utf-8",
            )

            specs = parse_experiment_specs([], scan_dir=root)

        self.assertEqual(specs, [("reconciliation", attribution)])


class AttributionTests(unittest.TestCase):
    def test_normalize_index_weight_frame_converts_percent_weights(self) -> None:
        raw = pd.DataFrame(
            {
                "日期": ["2024-01-02", "2024-01-02"],
                "指数代码": ["000300", "000300"],
                "成分券代码": ["000001", "600000"],
                "成分券名称": ["平安银行", "浦发银行"],
                "权重": [60.0, 40.0],
            }
        )

        weights = normalize_index_weight_frame(raw, normalize=True)

        self.assertEqual(weights["symbol"].tolist(), ["000001.SZ", "600000.SH"])
        self.assertAlmostEqual(float(weights["weight"].sum()), 1.0)
        self.assertAlmostEqual(float(weights.loc[weights["symbol"] == "000001.SZ", "weight"].iloc[0]), 0.6)

    def test_normalize_index_weight_frame_converts_small_percent_weights_without_normalizing(self) -> None:
        raw = pd.DataFrame(
            {
                "日期": ["2024-01-02", "2024-01-02"],
                "成分券代码": ["000001", "600000"],
                "权重": [0.60, 0.40],
            }
        )

        weights = normalize_index_weight_frame(raw, normalize=False)

        self.assertAlmostEqual(float(weights.loc[weights["symbol"] == "000001.SZ", "weight"].iloc[0]), 0.006)
        self.assertAlmostEqual(float(weights["weight"].sum()), 0.010)

    def test_long_benchmark_weight_csv_normalizes_symbols_and_rows(self) -> None:
        dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
        columns = pd.Index(["000001.SZ", "600000.SH", "300750.SZ"])

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "benchmark_long.csv"
            path.write_text(
                "trade_date,code,index_weight\n"
                "2024-01-02,000001,2\n"
                "2024-01-02,600000,1\n"
                "2024-01-03,300750,3\n",
                encoding="utf-8",
            )

            weights = read_benchmark_weights_csv(path, dates, columns, normalize=True)

        self.assertAlmostEqual(float(weights.loc[dates[0], "000001.SZ"]), 2 / 3)
        self.assertAlmostEqual(float(weights.loc[dates[0], "600000.SH"]), 1 / 3)
        self.assertAlmostEqual(float(weights.loc[dates[0]].sum()), 1.0)
        self.assertAlmostEqual(float(weights.loc[dates[1], "300750.SZ"]), 1.0)

    def test_wide_benchmark_weight_csv_aligns_dates_and_columns(self) -> None:
        dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
        columns = pd.Index(["000001.SZ", "600000.SH", "300750.SZ"])

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "benchmark_wide.csv"
            path.write_text(
                "Date,000001,600000,999999\n"
                "2024-01-02,0.20,0.80,0.50\n"
                "2024-01-04,0.60,0.40,0.00\n",
                encoding="utf-8",
            )

            weights = read_benchmark_weights_csv(path, dates, columns, normalize=False)

        self.assertAlmostEqual(float(weights.loc[dates[0], "000001.SZ"]), 0.20)
        self.assertAlmostEqual(float(weights.loc[dates[0], "600000.SH"]), 0.80)
        self.assertAlmostEqual(float(weights.loc[dates[0], "300750.SZ"]), 0.0)
        self.assertAlmostEqual(float(weights.loc[dates[1]].sum()), 0.0)
        self.assertAlmostEqual(float(weights.loc[dates[2], "000001.SZ"]), 0.60)

    def test_sparse_benchmark_weight_csv_can_forward_fill(self) -> None:
        dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
        columns = pd.Index(["000001.SZ", "600000.SH"])

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "benchmark_sparse.csv"
            path.write_text(
                "Date,000001,600000\n"
                "2024-01-02,0.25,0.75\n"
                "2024-01-04,0.60,0.40\n",
                encoding="utf-8",
            )

            weights = read_benchmark_weights_csv(path, dates, columns, normalize=False, fill_method="ffill")

        self.assertAlmostEqual(float(weights.loc[dates[1], "000001.SZ"]), 0.25)
        self.assertAlmostEqual(float(weights.loc[dates[1], "600000.SH"]), 0.75)
        self.assertAlmostEqual(float(weights.loc[dates[2], "000001.SZ"]), 0.60)

    def test_benchmark_fallback_can_be_disabled(self) -> None:
        dates = pd.to_datetime(["2024-01-02"])
        columns = pd.Index(["000001.SZ"])
        config = {"_project_root": str(PROJECT_ROOT), "attribution": {"benchmark_fallback": "none"}}

        weights, source = load_or_build_benchmark_weights(config, dates, columns, eligible=None)

        self.assertIsNone(weights)
        self.assertEqual(source, "none")

    def test_configured_benchmark_loader_does_not_build_fallback(self) -> None:
        dates = pd.to_datetime(["2024-01-02"])
        columns = pd.Index(["000001.SZ"])
        config = {
            "_project_root": str(PROJECT_ROOT),
            "attribution": {"benchmark_fallback": "equal_weight_eligible"},
        }

        weights, source = load_configured_benchmark_weights(config, dates, columns)

        self.assertIsNone(weights)
        self.assertEqual(source, "none")

    def test_missing_benchmark_weight_csv_raises_file_not_found(self) -> None:
        dates = pd.to_datetime(["2024-01-02"])
        columns = pd.Index(["000001.SZ"])
        config = {
            "_project_root": str(PROJECT_ROOT),
            "attribution": {"benchmark_weights_file": "data/benchmarks/missing.csv"},
        }

        with self.assertRaises(FileNotFoundError):
            load_or_build_benchmark_weights(config, dates, columns, eligible=None)

    def test_equal_weight_benchmark_uses_lagged_eligible_universe(self) -> None:
        dates = pd.to_datetime(["2024-01-01", "2024-01-02"])
        eligible = pd.DataFrame(
            {
                "A": [True, False],
                "B": [True, True],
                "C": [False, True],
            },
            index=dates,
        )

        benchmark = build_equal_weight_benchmark(eligible, dates, pd.Index(["A", "B", "C"]), lag_days=1)

        self.assertAlmostEqual(float(benchmark.loc[dates[0]].sum()), 0.0)
        self.assertAlmostEqual(float(benchmark.loc[dates[1], "A"]), 0.5)
        self.assertAlmostEqual(float(benchmark.loc[dates[1], "B"]), 0.5)
        self.assertAlmostEqual(float(benchmark.loc[dates[1], "C"]), 0.0)

    def test_relative_group_attribution_decomposes_active_return(self) -> None:
        dates = pd.to_datetime(["2024-01-01"])
        returns = pd.DataFrame({"A": [0.10], "B": [0.00]}, index=dates)
        portfolio = pd.DataFrame({"A": [1.00], "B": [0.00]}, index=dates)
        benchmark = pd.DataFrame({"A": [0.50], "B": [0.50]}, index=dates)
        metadata = pd.DataFrame(
            {
                "symbol": ["A", "B"],
                "industry": ["Tech", "Bank"],
                "board": ["Main", "Main"],
            }
        ).set_index("symbol", drop=False)

        outputs = compute_relative_group_attribution(returns, portfolio, benchmark, metadata, "industry")

        self.assertAlmostEqual(float(outputs["daily_allocation"].loc[dates[0], "Tech"]), 0.05)
        self.assertAlmostEqual(float(outputs["daily_active"].sum(axis=1).loc[dates[0]]), 0.05)
        total = outputs["daily_allocation"] + outputs["daily_selection"] + outputs["daily_interaction"]
        self.assertAlmostEqual(float(total.sum(axis=1).loc[dates[0]]), float(outputs["daily_active"].sum(axis=1).loc[dates[0]]))

    def test_style_attribution_decomposes_linear_returns(self) -> None:
        dates = pd.to_datetime(["2024-01-01"])
        returns = pd.DataFrame({"A": [0.03], "B": [-0.01]}, index=dates)
        weights = pd.DataFrame({"A": [0.50], "B": [0.50]}, index=dates)
        style_factors = {"momentum": pd.DataFrame({"A": [1.0], "B": [-1.0]}, index=dates)}

        outputs = compute_style_return_attribution(returns, weights, style_factors, min_obs=2)

        factor_return = float(outputs["daily_style_factor_returns"].loc[dates[0], "momentum"])
        style_contribution = float(outputs["daily_style_contribution"].loc[dates[0], "momentum"])
        model_error = float(outputs["daily_style_model_attribution"].loc[dates[0], "model_error"])
        residual_contribution = float(outputs["daily_style_model_attribution"].loc[dates[0], "residual_contribution"])
        attribution_gap = float(outputs["daily_style_model_attribution"].loc[dates[0], "attribution_gap"])

        self.assertAlmostEqual(factor_return, 0.02)
        self.assertAlmostEqual(style_contribution, 0.0)
        self.assertAlmostEqual(model_error, 0.0)
        self.assertAlmostEqual(residual_contribution, 0.0)
        self.assertAlmostEqual(attribution_gap, 0.0)

    def test_style_attribution_reports_symbol_residual_contributions(self) -> None:
        dates = pd.to_datetime(["2024-01-01"])
        returns = pd.DataFrame({"A": [0.00], "B": [0.02], "C": [0.00]}, index=dates)
        weights = pd.DataFrame({"A": [0.20], "B": [0.50], "C": [0.30]}, index=dates)
        style_factors = {"momentum": pd.DataFrame({"A": [-1.0], "B": [0.0], "C": [1.0]}, index=dates)}

        outputs = compute_style_return_attribution(returns, weights, style_factors, min_obs=3)

        residual_by_symbol = outputs["daily_style_residual_contribution"].loc[dates[0]]
        model_residual = float(outputs["daily_style_model_attribution"].loc[dates[0], "residual_contribution"])
        summary = outputs["style_residual_contribution_summary"]

        self.assertAlmostEqual(float(residual_by_symbol.sum()), model_residual)
        self.assertIn("B", summary.index)
        self.assertAlmostEqual(float(summary.loc["B", "latest_contribution"]), float(residual_by_symbol.loc["B"]))

    def test_relative_style_attribution_decomposes_active_returns(self) -> None:
        dates = pd.to_datetime(["2024-01-01"])
        returns = pd.DataFrame({"A": [0.03], "B": [-0.01]}, index=dates)
        portfolio = pd.DataFrame({"A": [1.00], "B": [0.00]}, index=dates)
        benchmark = pd.DataFrame({"A": [0.50], "B": [0.50]}, index=dates)
        style_factors = {"momentum": pd.DataFrame({"A": [1.0], "B": [-1.0]}, index=dates)}

        outputs = compute_relative_style_attribution(returns, portfolio, benchmark, style_factors, min_obs=2)

        factor_return = float(outputs["daily_factor_returns"].loc[dates[0], "momentum"])
        active_exposure = float(outputs["active_exposure"].loc[dates[0], "momentum"])
        style_contribution = float(outputs["daily_contribution"].loc[dates[0], "momentum"])
        model = outputs["daily_model_attribution"].loc[dates[0]]

        self.assertAlmostEqual(factor_return, 0.02)
        self.assertAlmostEqual(active_exposure, 1.0)
        self.assertAlmostEqual(style_contribution, 0.02)
        self.assertAlmostEqual(float(model["actual_active_return"]), 0.02)
        self.assertAlmostEqual(float(model["modeled_active_return"]), 0.02)
        self.assertAlmostEqual(float(model["attributed_active_return"]), 0.02)
        self.assertAlmostEqual(float(model["attribution_gap"]), 0.0)
        self.assertAlmostEqual(float(model["model_error"]), 0.0)

    def test_relative_style_attribution_reports_symbol_residual_contributions(self) -> None:
        dates = pd.to_datetime(["2024-01-01"])
        returns = pd.DataFrame({"A": [0.00], "B": [0.02], "C": [0.00]}, index=dates)
        portfolio = pd.DataFrame({"A": [0.00], "B": [1.00], "C": [0.00]}, index=dates)
        benchmark = pd.DataFrame({"A": [1 / 3], "B": [1 / 3], "C": [1 / 3]}, index=dates)
        style_factors = {"momentum": pd.DataFrame({"A": [-1.0], "B": [0.0], "C": [1.0]}, index=dates)}

        outputs = compute_relative_style_attribution(returns, portfolio, benchmark, style_factors, min_obs=3)

        residual_by_symbol = outputs["daily_residual_contribution"].loc[dates[0]]
        model_residual = float(outputs["daily_model_attribution"].loc[dates[0], "residual_contribution"])
        summary = outputs["residual_contribution_summary"]

        self.assertAlmostEqual(float(residual_by_symbol.sum()), model_residual)
        self.assertIn("B", summary.index)
        self.assertAlmostEqual(float(summary.loc["B", "latest_contribution"]), float(residual_by_symbol.loc["B"]))

    def test_return_attribution_emits_relative_style_outputs_when_benchmark_is_available(self) -> None:
        dates = pd.to_datetime(["2024-01-01", "2024-01-02"])
        symbols = pd.Index([f"S{i}" for i in range(8)])
        exposures = pd.Series([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0], index=symbols)
        second_day_returns = 0.01 + 0.02 * exposures
        close = pd.DataFrame(100.0, index=dates, columns=symbols)
        close.loc[dates[1]] = 100.0 * (1.0 + second_day_returns)
        weights = pd.DataFrame(0.0, index=dates, columns=symbols)
        weights["S7"] = 1.0
        benchmark = pd.DataFrame(1.0 / len(symbols), index=dates, columns=symbols)
        metadata = pd.DataFrame(
            {
                "symbol": symbols,
                "industry": ["Tech", "Bank", "Tech", "Bank", "Tech", "Bank", "Tech", "Bank"],
                "board": ["Main"] * len(symbols),
            }
        ).set_index("symbol", drop=False)
        style_factors = {"momentum": pd.DataFrame([exposures, exposures], index=dates)}

        outputs = compute_return_attribution(close, weights, metadata, style_factors=style_factors, benchmark_weights=benchmark)

        self.assertIn("relative_style_summary", outputs)
        self.assertIn("relative_style_daily_model_attribution", outputs)
        self.assertIn("relative_style_daily_residual_contribution", outputs)
        self.assertIn("relative_style_residual_contribution_summary", outputs)
        residual_summary = outputs["relative_style_residual_contribution_summary"]
        self.assertIn("industry", residual_summary.columns)
        self.assertIn("board", residual_summary.columns)
        self.assertAlmostEqual(float(outputs["relative_style_daily_model_attribution"].loc[dates[1], "actual_active_return"]), 0.07)

    def test_model_reconciliation_summary_reports_attribution_gaps(self) -> None:
        dates = pd.to_datetime(["2024-01-01", "2024-01-02"])
        outputs = {
            "daily_style_model_attribution": pd.DataFrame(
                {
                    "actual_gross_return": [0.01, 0.02],
                    "attributed_gross_return": [0.01, 0.019],
                    "attribution_gap": [0.0, 0.001],
                },
                index=dates,
            ),
            "relative_style_daily_model_attribution": pd.DataFrame(
                {
                    "actual_active_return": [0.00, 0.03],
                    "attributed_active_return": [0.00, 0.0295],
                    "attribution_gap": [0.0, 0.0005],
                },
                index=dates,
            ),
        }

        summary = build_model_reconciliation_summary(outputs)
        by_model = {row["model"]: row for _, row in summary.iterrows()}

        self.assertAlmostEqual(float(by_model["style"]["max_abs_attribution_gap"]), 0.001)
        self.assertAlmostEqual(float(by_model["relative_style"]["latest_attribution_gap"]), 0.0005)
        self.assertAlmostEqual(float(by_model["relative_style"]["latest_attributed_return"]), 0.0295)

    def test_model_reconciliation_summary_can_be_saved(self) -> None:
        summary = pd.DataFrame(
            {
                "model": ["style"],
                "observations": [2],
                "max_abs_attribution_gap": [0.001],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = save_model_reconciliation_summary(summary, Path(tmpdir))
            saved = pd.read_csv(path)

        self.assertIsNotNone(path)
        self.assertEqual(saved.loc[0, "model"], "style")
        self.assertAlmostEqual(float(saved.loc[0, "max_abs_attribution_gap"]), 0.001)

    def test_save_attribution_outputs_uses_semantic_index_labels(self) -> None:
        dates = pd.to_datetime(["2024-01-01"])
        outputs = {
            "daily_position_contribution": pd.DataFrame({"A": [0.01]}, index=dates),
            "style_contribution_summary": pd.DataFrame({"total_contribution": [0.10]}, index=pd.Index(["mom_12_1"])),
            "style_residual_contribution_summary": pd.DataFrame({"total_contribution": [0.05]}, index=pd.Index(["600519.SH"])),
            "relative_industry_summary": pd.DataFrame({"total_active": [0.20]}, index=pd.Index(["Banks"])),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = save_attribution_outputs(outputs, tmpdir)
            daily_header = paths["daily_position_contribution"].read_text(encoding="utf-8").splitlines()[0]
            style_header = paths["style_contribution_summary"].read_text(encoding="utf-8").splitlines()[0]
            residual_header = paths["style_residual_contribution_summary"].read_text(encoding="utf-8").splitlines()[0]
            industry_header = paths["relative_industry_summary"].read_text(encoding="utf-8").splitlines()[0]

        self.assertEqual(daily_header, "Date,A")
        self.assertEqual(style_header, "factor,total_contribution")
        self.assertEqual(residual_header, "symbol,total_contribution")
        self.assertEqual(industry_header, "group,total_active")


if __name__ == "__main__":
    unittest.main()
