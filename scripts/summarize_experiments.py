from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize existing A-share research experiment outputs.")
    parser.add_argument(
        "--experiment",
        action="append",
        default=[],
        help="Experiment spec as name=path. Can be repeated. If omitted, --scan-dir is scanned.",
    )
    parser.add_argument("--scan-dir", default="outputs", help="Directory whose direct children are scanned when --experiment is omitted.")
    parser.add_argument("--out-dir", default="outputs/experiment_summary")
    parser.add_argument("--top-k", type=int, default=12)
    return parser.parse_args()


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_experiment_specs(specs: list[str], scan_dir: str | Path | None = None) -> list[tuple[str, Path]]:
    if specs:
        parsed = []
        for raw in specs:
            if "=" not in raw:
                raise ValueError(f"Expected experiment spec as name=path, got: {raw}")
            name, path = raw.split("=", 1)
            name = name.strip()
            if not name:
                raise ValueError(f"Experiment name is empty in spec: {raw}")
            parsed.append((name, resolve_path(path.strip())))
        return parsed

    root = resolve_path(scan_dir or "outputs")
    if not root.exists():
        raise FileNotFoundError(f"Scan directory does not exist: {root}")
    children = [path for path in root.iterdir() if path.is_dir() and looks_like_experiment_dir(path)]
    return [(path.name, path) for path in sorted(children)]


def looks_like_experiment_dir(path: Path) -> bool:
    return any(
        [
            (path / "metrics.csv").exists(),
            (path / "summary.csv").exists(),
            (path / "factor_summary.csv").exists(),
            (path / "factor_diagnostics" / "factor_summary.csv").exists(),
            (path / "full" / "metrics.csv").exists(),
            (path / "style_contribution_summary.csv").exists(),
            (path / "relative_style_summary.csv").exists(),
            (path / "daily_style_model_attribution.csv").exists(),
            (path / "style_residual_contribution_summary.csv").exists(),
            (path / "relative_style_residual_contribution_summary.csv").exists(),
            (path / "model_reconciliation_summary.csv").exists(),
            (path / "research_audit_summary.csv").exists(),
        ]
    )


def summarize_experiments(experiments: list[tuple[str, Path]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for name, path in experiments:
        if not path.exists():
            rows.append({"experiment": name, "source_path": str(path), "source_type": "missing", "status": "missing"})
            continue
        rows.extend(summarize_one_experiment(name, path))
    if not rows:
        return pd.DataFrame()
    summary = pd.DataFrame(rows)
    return sort_experiment_summary(summary)


def summarize_one_experiment(name: str, path: Path) -> list[dict[str, Any]]:
    summary_path = path / "summary.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        if "factor_set" in summary.columns:
            return summarize_factor_set_comparison(name, path, summary)
        if is_parameter_grid_summary(summary):
            return summarize_parameter_grid(name, path, summary)
        if is_universe_comparison_summary(summary):
            return summarize_universe_comparison(name, path, summary)
        if "period" in summary.columns:
            return [summarize_walk_forward(name, path, summary)]

    row: dict[str, Any] = {"experiment": name, "source_path": str(path), "source_type": "experiment", "status": "ok"}
    metrics_path = path / "metrics.csv"
    if metrics_path.exists():
        row.update(read_backtest_metrics(metrics_path))
    full_metrics_path = path / "full" / "metrics.csv"
    if full_metrics_path.exists():
        row.update({f"full_{key}": value for key, value in read_backtest_metrics(full_metrics_path).items()})
    diagnostics_path = path / "factor_summary.csv"
    if not diagnostics_path.exists():
        diagnostics_path = path / "factor_diagnostics" / "factor_summary.csv"
    if diagnostics_path.exists():
        row.update(read_factor_diagnostics(path if (path / "factor_summary.csv").exists() else path / "factor_diagnostics"))
        if not metrics_path.exists() and not full_metrics_path.exists():
            row["source_type"] = "factor_diagnostics"
    attribution = read_attribution_outputs(path)
    if attribution:
        row.update(attribution)
        if not metrics_path.exists() and not full_metrics_path.exists() and not diagnostics_path.exists():
            row["source_type"] = "attribution"
    research_audit_path = path / "research_audit_summary.csv"
    if research_audit_path.exists():
        row.update(read_research_audit_summary(research_audit_path))
        manifest_path = path / "manifest.csv"
        if manifest_path.exists():
            row.update(read_research_audit_manifest(manifest_path))
        row["source_type"] = "research_audit"
    if len(row) == 4:
        row["status"] = "unrecognized"
    return [row]


def read_backtest_metrics(path: Path) -> dict[str, Any]:
    frame = pd.read_csv(path)
    out: dict[str, Any] = {}
    required = {"sleeve", "metric", "value"}
    if not required.issubset(frame.columns):
        return out
    for _, row in frame.iterrows():
        out[f"{row['sleeve']}_{row['metric']}"] = row["value"]
    return out


def summarize_walk_forward(name: str, path: Path, summary: pd.DataFrame) -> dict[str, Any]:
    row: dict[str, Any] = {"experiment": name, "source_path": str(path), "source_type": "walk_forward", "status": "ok"}
    for _, period_row in summary.iterrows():
        period = str(period_row["period"])
        for column, value in period_row.items():
            if column == "period":
                continue
            row[f"{period}_{column}"] = value
    return row


def summarize_factor_set_comparison(name: str, path: Path, summary: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, source_row in summary.iterrows():
        factor_set = str(source_row["factor_set"])
        period = str(source_row.get("period", "full"))
        row: dict[str, Any] = {
            "experiment": f"{name}:{factor_set}:{period}",
            "experiment_group": name,
            "factor_set": factor_set,
            "period": period,
            "source_path": str(path),
            "source_type": "factor_set_comparison",
            "status": "ok",
        }
        for column, value in source_row.items():
            if column not in row:
                row[column] = value
        rows.append(row)
    return rows


def is_parameter_grid_summary(summary: pd.DataFrame) -> bool:
    return {"name", "period", "weighting", "top_n"}.issubset(summary.columns)


def summarize_parameter_grid(name: str, path: Path, summary: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    manifest = read_parameter_grid_manifest(path / "manifest.json")
    for _, source_row in summary.iterrows():
        variant = str(source_row["name"])
        period = str(source_row.get("period", "full"))
        row: dict[str, Any] = {
            "experiment": f"{name}:{variant}:{period}",
            "experiment_group": name,
            "variant": variant,
            "period": period,
            "source_path": str(path),
            "source_type": "parameter_grid",
            "status": "ok",
        }
        for column, value in source_row.items():
            if column == "name":
                continue
            if column not in row:
                row[column] = value
        row.update(manifest)
        rows.append(row)
    return rows


def read_parameter_grid_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    out: dict[str, Any] = {}
    for source, target in [
        ("variant_count", "grid_variant_count"),
        ("row_count", "grid_row_count"),
        ("top_k", "grid_top_k"),
        ("train_start", "grid_train_start"),
        ("train_end", "grid_train_end"),
        ("test_start", "grid_test_start"),
        ("test_end", "grid_test_end"),
        ("benchmark_weights_source", "grid_benchmark_weights_source"),
    ]:
        if source in manifest:
            out[target] = manifest[source]
    if "synthetic" in manifest:
        out["grid_synthetic"] = bool(manifest["synthetic"])
    periods = manifest.get("periods")
    if isinstance(periods, list):
        out["grid_periods"] = ";".join(str(period) for period in periods)
    output_files = manifest.get("output_files")
    if isinstance(output_files, dict):
        out["grid_output_file_count"] = int(len(output_files))
    return out


def is_universe_comparison_summary(summary: pd.DataFrame) -> bool:
    return {"variant", "period", "loaded_symbols", "avg_eligible_names"}.issubset(summary.columns)


def summarize_universe_comparison(name: str, path: Path, summary: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, source_row in summary.iterrows():
        variant = str(source_row["variant"])
        period = str(source_row.get("period", "full"))
        row: dict[str, Any] = {
            "experiment": f"{name}:{variant}:{period}",
            "experiment_group": name,
            "variant": variant,
            "period": period,
            "source_path": str(path),
            "source_type": "universe_comparison",
            "status": "ok",
        }
        for column, value in source_row.items():
            if column not in row:
                row[column] = value
        rows.append(row)
    return rows


def read_factor_diagnostics(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    factor_summary_path = path / "factor_summary.csv"
    if factor_summary_path.exists():
        summary = pd.read_csv(factor_summary_path)
        if not summary.empty:
            best = summary.iloc[0]
            out["best_factor"] = best.get("factor")
            for metric in ["observations", "mean_rank_ic", "rank_ic_tstat", "rank_ic_hit_rate", "mean_top_bottom_spread", "spread_tstat"]:
                if metric in best:
                    out[f"best_factor_{metric}"] = best[metric]
            out["diagnostic_factor_count"] = int(summary["factor"].nunique()) if "factor" in summary else int(len(summary))

    top_validation_path = path / "top_validation.csv"
    if top_validation_path.exists():
        top_validation = pd.read_csv(top_validation_path)
        if not top_validation.empty:
            best_validation = top_validation.iloc[0]
            out["best_validation_factor"] = best_validation.get("factor")
            for metric in ["mean_rank_ic", "rank_ic_tstat", "rank_ic_hit_rate", "mean_top_bottom_spread", "spread_tstat"]:
                if metric in best_validation:
                    out[f"best_validation_{metric}"] = best_validation[metric]

    unstable_path = path / "unstable_factors.csv"
    if unstable_path.exists():
        unstable = pd.read_csv(unstable_path)
        out["unstable_factor_count"] = int(len(unstable))
        if "risk_score" in unstable:
            risk = pd.to_numeric(unstable["risk_score"], errors="coerce").fillna(0)
            out["high_risk_unstable_factor_count"] = int((risk >= 3).sum())
            out["max_unstable_factor_risk_score"] = float(risk.max()) if not risk.empty else 0.0
        if "factor" in unstable and not unstable.empty:
            out["top_unstable_factors"] = ";".join(unstable.head(5)["factor"].astype(str).tolist())
    return out


def read_research_audit_summary(path: Path) -> dict[str, Any]:
    frame = pd.read_csv(path)
    if frame.empty or "status" not in frame.columns:
        return {}
    out: dict[str, Any] = {}
    statuses = frame["status"].astype(str).str.lower().str.strip()
    for status in ["fail", "warn", "pass", "info"]:
        out[f"audit_{status}_count"] = int((statuses == status).sum())
    out["audit_check_count"] = int(len(frame))
    if "severity" in frame:
        severity = pd.to_numeric(frame["severity"], errors="coerce").fillna(0)
        out["audit_max_severity"] = float(severity.max()) if not severity.empty else 0.0
        ranked = frame.assign(_severity=severity).sort_values(["_severity"], ascending=False)
    else:
        out["audit_max_severity"] = 0.0
        ranked = frame.copy()
    action_rows = ranked.loc[ranked["status"].astype(str).str.lower().isin(["fail", "warn"])]
    if not action_rows.empty:
        top = action_rows.iloc[0]
        out["audit_top_status"] = top.get("status")
        out["audit_top_area"] = top.get("area")
        out["audit_top_check"] = top.get("check")
        out["audit_top_detail"] = top.get("detail")
    return out


def read_research_audit_manifest(path: Path) -> dict[str, Any]:
    frame = pd.read_csv(path)
    if frame.empty or "step" not in frame.columns:
        return {}
    out: dict[str, Any] = {"audit_step_count": int(len(frame))}
    if "status" in frame:
        statuses = frame["status"].astype(str).str.lower().str.strip()
        for status in ["passed", "failed", "skipped"]:
            out[f"audit_step_{status}_count"] = int((statuses == status).sum())
        for status, target in [("failed", "audit_failed_steps"), ("skipped", "audit_skipped_steps")]:
            steps = frame.loc[statuses == status, "step"].astype(str).tolist()
            if steps:
                out[target] = ";".join(steps)
    if "elapsed_seconds" in frame:
        elapsed = pd.to_numeric(frame["elapsed_seconds"], errors="coerce").dropna()
        if not elapsed.empty:
            out["audit_total_elapsed_seconds"] = float(elapsed.sum())
            out["audit_max_step_elapsed_seconds"] = float(elapsed.max())
    return out


def read_attribution_outputs(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    style_summary_path = path / "style_contribution_summary.csv"
    if style_summary_path.exists():
        out.update(read_style_summary(style_summary_path, prefix="style"))
    relative_style_summary_path = path / "relative_style_summary.csv"
    if relative_style_summary_path.exists():
        out.update(read_style_summary(relative_style_summary_path, prefix="relative_style"))
    style_residual_summary_path = path / "style_residual_contribution_summary.csv"
    if style_residual_summary_path.exists():
        out.update(read_symbol_contribution_summary(style_residual_summary_path, prefix="style_residual"))
    relative_style_residual_summary_path = path / "relative_style_residual_contribution_summary.csv"
    if relative_style_residual_summary_path.exists():
        out.update(read_symbol_contribution_summary(relative_style_residual_summary_path, prefix="relative_style_residual"))
    style_model_path = path / "daily_style_model_attribution.csv"
    if style_model_path.exists():
        out.update(read_model_reconciliation(style_model_path, prefix="style"))
    relative_style_model_path = path / "relative_style_daily_model_attribution.csv"
    if relative_style_model_path.exists():
        out.update(read_model_reconciliation(relative_style_model_path, prefix="relative_style"))
    model_reconciliation_summary_path = path / "model_reconciliation_summary.csv"
    if model_reconciliation_summary_path.exists():
        out.update(read_model_reconciliation_summary(model_reconciliation_summary_path))
    if out:
        out["attribution_output_count"] = int(
            sum(
                1
                for file_name in [
                    "style_contribution_summary.csv",
                    "relative_style_summary.csv",
                    "style_residual_contribution_summary.csv",
                    "relative_style_residual_contribution_summary.csv",
                    "daily_style_model_attribution.csv",
                    "relative_style_daily_model_attribution.csv",
                    "model_reconciliation_summary.csv",
                ]
                if (path / file_name).exists()
            )
        )
    return out


def read_style_summary(path: Path, prefix: str) -> dict[str, Any]:
    frame = pd.read_csv(path)
    if frame.empty:
        return {}
    top = frame.iloc[0]
    out: dict[str, Any] = {f"{prefix}_top_factor": top.get(frame.columns[0])}
    for column in [
        "total_contribution",
        "average_daily_contribution",
        "average_exposure",
        "average_active_exposure",
        "latest_exposure",
        "latest_active_exposure",
        "average_factor_return",
        "factor_return_vol",
    ]:
        if column in top:
            out[f"{prefix}_{column}"] = top[column]
    return out


def read_model_reconciliation_summary(path: Path) -> dict[str, Any]:
    frame = pd.read_csv(path)
    if frame.empty or "model" not in frame.columns:
        return {}
    out: dict[str, Any] = {}
    for _, row in frame.iterrows():
        model = str(row.get("model", "")).strip()
        if not model:
            continue
        prefix = model
        for source, target in [
            ("observations", "model_observations"),
            ("max_abs_attribution_gap", "max_abs_attribution_gap"),
            ("mean_abs_attribution_gap", "mean_abs_attribution_gap"),
            ("latest_attribution_gap", "latest_attribution_gap"),
            ("latest_actual_return", "latest_actual_return"),
            ("latest_attributed_return", "latest_attributed_return"),
        ]:
            if source in row:
                out[f"{prefix}_{target}"] = row[source]
    return out


def read_symbol_contribution_summary(path: Path, prefix: str) -> dict[str, Any]:
    frame = pd.read_csv(path)
    if frame.empty:
        return {}
    top = frame.iloc[0]
    out: dict[str, Any] = {f"{prefix}_top_symbol": top.get(frame.columns[0])}
    for metadata_column in ["name", "industry", "board"]:
        if metadata_column in top:
            out[f"{prefix}_top_{metadata_column}"] = top[metadata_column]
    for column in [
        "total_contribution",
        "average_daily_contribution",
        "average_contribution_when_active",
        "active_days",
        "latest_contribution",
    ]:
        if column in top:
            out[f"{prefix}_{column}"] = top[column]
    return out


def read_model_reconciliation(path: Path, prefix: str) -> dict[str, Any]:
    frame = pd.read_csv(path)
    if frame.empty or "attribution_gap" not in frame.columns:
        return {}
    gap = pd.to_numeric(frame["attribution_gap"], errors="coerce").dropna()
    if gap.empty:
        return {}
    out: dict[str, Any] = {
        f"{prefix}_model_observations": int(gap.count()),
        f"{prefix}_max_abs_attribution_gap": float(gap.abs().max()),
        f"{prefix}_mean_abs_attribution_gap": float(gap.abs().mean()),
        f"{prefix}_latest_attribution_gap": float(gap.iloc[-1]),
    }
    for column in [
        "actual_gross_return",
        "attributed_gross_return",
        "actual_active_return",
        "attributed_active_return",
    ]:
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce").dropna()
            if not values.empty:
                out[f"{prefix}_latest_{column}"] = float(values.iloc[-1])
    return out


def sort_experiment_summary(summary: pd.DataFrame) -> pd.DataFrame:
    sort_candidates = [
        "validation_relative_information_ratio",
        "relative_information_ratio",
        "validation_strategy_sharpe",
        "strategy_sharpe",
        "full_relative_information_ratio",
        "full_strategy_sharpe",
    ]
    sort_columns = [column for column in sort_candidates if column in summary.columns]
    if not sort_columns:
        return summary.sort_values(["source_type", "experiment"]).reset_index(drop=True)
    sortable = summary.copy()
    for column in sort_columns:
        sortable[column] = pd.to_numeric(sortable[column], errors="coerce")
    return sortable.sort_values(sort_columns + ["experiment"], ascending=[False] * len(sort_columns) + [True], na_position="last").reset_index(drop=True)


def save_experiment_summary(summary: pd.DataFrame, out_dir: Path, top_k: int) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": out_dir / "experiment_summary.csv",
        "top": out_dir / "top_experiments.csv",
        "report": out_dir / "experiment_report.md",
    }
    summary.to_csv(paths["summary"], index=False)
    top = select_top_experiments(summary, top_k)
    top.to_csv(paths["top"], index=False)
    paths["report"].write_text(render_experiment_report(summary, top), encoding="utf-8")
    return paths


def select_top_experiments(summary: pd.DataFrame, top_k: int) -> pd.DataFrame:
    if summary.empty:
        return summary
    if "status" in summary:
        summary = summary.loc[summary["status"] == "ok"].copy()
    return sort_experiment_summary(summary).head(top_k)


def render_experiment_report(summary: pd.DataFrame, top: pd.DataFrame) -> str:
    lines = [
        "# A-Share Experiment Summary",
        "",
        "## Overview",
        "",
        f"- experiments: {len(summary)}",
        f"- recognized: {int((summary.get('status') == 'ok').sum()) if 'status' in summary else len(summary)}",
        "",
        "## Top Experiments",
        "",
    ]
    if top.empty:
        lines.append("- No recognized experiment outputs were found.")
    else:
        columns = display_columns(top)
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("|" + "|".join(["---"] * len(columns)) + "|")
        for _, row in top.iterrows():
            lines.append("| " + " | ".join(format_cell(row.get(column, "")) for column in columns) + " |")
    lines.extend(
        [
            "",
            "## Reading Notes",
            "",
            "- Prefer validation-period information ratio and Sharpe when available; full-sample metrics are supporting context.",
            "- Compare turnover, blocked turnover, gross exposure, and unstable factor counts before treating a higher return as better.",
            "- Factor-set comparison rows are expanded by factor_set and period so train/validation/full behavior can be inspected separately.",
            "- Parameter-grid rows are expanded by variant and period so optimization constraints can be compared without collapsing variants.",
            "- Universe-comparison rows are expanded by variant and period so PIT universe effects can be inspected separately.",
            "- Attribution rows surface top style contributors and attribution_gap diagnostics; large gaps usually mean incomplete style exposure coverage.",
            "- Research audit rows surface fail/warn counts and the highest-severity finding so data-readiness issues can be compared with performance outputs.",
            "",
        ]
    )
    return "\n".join(lines)


def display_columns(frame: pd.DataFrame) -> list[str]:
    candidates = [
        "experiment",
        "source_type",
        "period",
        "variant",
        "factor_set",
        "validation_relative_information_ratio",
        "relative_information_ratio",
        "validation_strategy_sharpe",
        "strategy_sharpe",
        "validation_strategy_cagr",
        "strategy_cagr",
        "validation_strategy_max_drawdown",
        "strategy_max_drawdown",
        "strategy_avg_daily_buy_turnover",
        "strategy_avg_blocked_buy_turnover",
        "weighting",
        "turnover_buffer",
        "max_turnover",
        "top_n",
        "max_weight",
        "constraints_enabled",
        "industry_max_weight",
        "industry_active_weight_limit",
        "board_max_weight",
        "board_active_weight_limit",
        "style_exposure_limits",
        "avg_effective_names",
        "avg_max_industry_weight",
        "avg_max_board_weight",
        "loaded_symbols",
        "avg_eligible_names",
        "avg_eligible_names_delta_vs_current_static",
        "avg_target_names",
        "avg_actual_names",
        "strategy_cagr_delta_vs_current_static",
        "strategy_sharpe_delta_vs_current_static",
        "relative_information_ratio_delta_vs_current_static",
        "grid_variant_count",
        "grid_row_count",
        "grid_periods",
        "grid_top_k",
        "grid_synthetic",
        "grid_benchmark_weights_source",
        "grid_output_file_count",
        "high_risk_unstable_factor_count",
        "best_validation_factor",
        "best_factor",
        "audit_fail_count",
        "audit_warn_count",
        "audit_pass_count",
        "audit_info_count",
        "audit_max_severity",
        "audit_top_status",
        "audit_top_area",
        "audit_top_check",
        "audit_top_detail",
        "audit_step_count",
        "audit_step_passed_count",
        "audit_step_failed_count",
        "audit_step_skipped_count",
        "audit_failed_steps",
        "audit_skipped_steps",
        "audit_total_elapsed_seconds",
        "audit_max_step_elapsed_seconds",
        "relative_style_top_factor",
        "relative_style_total_contribution",
        "relative_style_residual_top_symbol",
        "relative_style_residual_top_name",
        "relative_style_residual_top_industry",
        "relative_style_residual_top_board",
        "relative_style_residual_total_contribution",
        "relative_style_max_abs_attribution_gap",
        "style_top_factor",
        "style_total_contribution",
        "style_residual_top_symbol",
        "style_residual_top_name",
        "style_residual_top_industry",
        "style_residual_top_board",
        "style_residual_total_contribution",
        "style_max_abs_attribution_gap",
    ]
    return [column for column in candidates if column in frame.columns]


def format_cell(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace("|", "\\|")


def main() -> int:
    args = parse_args()
    experiments = parse_experiment_specs(args.experiment, scan_dir=args.scan_dir)
    summary = summarize_experiments(experiments)
    paths = save_experiment_summary(summary, resolve_path(args.out_dir), args.top_k)
    print(f"Experiments summarized: {len(summary)}")
    for name, path in paths.items():
        print(f"{name}: {path}")
    if not summary.empty:
        print("\nTop experiments:")
        print(select_top_experiments(summary, args.top_k)[display_columns(summary)].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
