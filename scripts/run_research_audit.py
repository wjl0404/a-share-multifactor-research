from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.audit import PRICE_FACTOR_NAMES
from cn_multifactor.config import load_config, resolve_path


DEFAULT_AUDIT_THRESHOLDS: dict[str, Any] = {
    "price_coverage_warn": 0.95,
    "price_coverage_fail": 0.90,
    "daily_status_symbol_overlap_warn": 0.95,
    "daily_status_symbol_overlap_fail": 0.80,
    "fundamentals_missing_announce_warn": 0.01,
    "fundamentals_missing_announce_fail": 0.05,
    "fundamentals_symbol_overlap_warn": 0.95,
    "fundamentals_symbol_overlap_fail": 0.80,
    "factor_coverage_avg_warn": 0.80,
    "factor_coverage_avg_fail": 0.60,
    "factor_coverage_min_warn": 0.60,
    "factor_coverage_min_fail": 0.40,
    "unstable_factor_high_risk_score": 3,
    "max_high_risk_unstable_factors": 0,
    "min_latest_eligible_names": None,
    "min_average_eligible_names": None,
    "min_latest_scored_names": None,
}

STATUS_SEVERITY = {"fail": 3, "warn": 2, "info": 1, "pass": 0}
AREA_ORDER = {
    "workflow": 0,
    "data": 1,
    "eligibility": 2,
    "fundamentals": 3,
    "factor_coverage": 4,
    "factor_diagnostics": 5,
}


@dataclass
class AuditStep:
    name: str
    command: list[str]
    out_dir: Path
    skip_reason: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the A-share research audit workflow.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.example.yml"))
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic market data where supported.")
    parser.add_argument("--out-dir", default="outputs/research_audit")
    parser.add_argument("--continue-on-error", action="store_true", help="Keep running later audit steps if one step fails.")
    parser.add_argument("--skip-data-audit", action="store_true")
    parser.add_argument("--skip-eligibility-audit", action="store_true")
    parser.add_argument("--skip-fundamentals-audit", action="store_true")
    parser.add_argument("--skip-factor-coverage-audit", action="store_true")
    parser.add_argument("--skip-factor-diagnostics", action="store_true")
    parser.add_argument("--horizon-days", type=int, default=21)
    parser.add_argument("--quantile", type=float, default=0.20)
    parser.add_argument("--train-start", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--test-start", default="2022-01-01")
    parser.add_argument("--test-end", default=None)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--min-ic-drop", type=float, default=0.05)
    parser.add_argument("--min-hit-rate-drop", type=float, default=0.10)
    parser.add_argument("--min-validation-observations", type=int, default=12)
    return parser.parse_args()


def resolve_output_dir(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def has_configured_fundamental_factors(config: dict[str, Any]) -> bool:
    for name, raw_weight in (config.get("factor_weights", {}) or {}).items():
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError):
            continue
        if weight != 0.0 and name not in PRICE_FACTOR_NAMES:
            return True
    return False


def load_audit_thresholds(config: dict[str, Any]) -> dict[str, Any]:
    thresholds = dict(DEFAULT_AUDIT_THRESHOLDS)
    configured = ((config.get("research_audit", {}) or {}).get("thresholds", {}) or {})
    for key, value in configured.items():
        if key in thresholds:
            thresholds[key] = value
    return thresholds


def threshold_float(thresholds: dict[str, Any], key: str) -> float:
    value = thresholds.get(key)
    if value is None:
        raise ValueError(f"Threshold {key} is required")
    return float(value)


def threshold_int_or_default(thresholds: dict[str, Any], key: str, default: int) -> int:
    value = thresholds.get(key)
    return default if value is None else int(value)


def build_audit_steps(args: argparse.Namespace, config: dict[str, Any]) -> list[AuditStep]:
    base_out_dir = resolve_output_dir(args.out_dir)
    config_path = str(args.config)
    steps: list[AuditStep] = []

    def script_command(script_name: str, step_out_dir: Path, supports_synthetic: bool = True) -> list[str]:
        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / script_name),
            "--config",
            config_path,
            "--out-dir",
            str(step_out_dir),
        ]
        if args.synthetic and supports_synthetic:
            command.append("--synthetic")
        return command

    data_out = base_out_dir / "data_audit"
    if args.skip_data_audit:
        steps.append(AuditStep("data_audit", [], data_out, "disabled by --skip-data-audit"))
    elif args.synthetic:
        steps.append(AuditStep("data_audit", [], data_out, "skipped because synthetic data has no source CSV coverage to audit"))
    else:
        steps.append(AuditStep("data_audit", script_command("run_data_audit.py", data_out, supports_synthetic=False), data_out))

    eligibility_out = base_out_dir / "eligibility_audit"
    if args.skip_eligibility_audit:
        steps.append(AuditStep("eligibility_audit", [], eligibility_out, "disabled by --skip-eligibility-audit"))
    else:
        steps.append(AuditStep("eligibility_audit", script_command("run_eligibility_audit.py", eligibility_out), eligibility_out))

    fundamentals_out = base_out_dir / "fundamentals_audit"
    fundamentals_file = resolve_path(config, (config.get("data", {}) or {}).get("fundamentals_file"))
    if args.skip_fundamentals_audit:
        steps.append(AuditStep("fundamentals_audit", [], fundamentals_out, "disabled by --skip-fundamentals-audit"))
    elif not has_configured_fundamental_factors(config):
        steps.append(AuditStep("fundamentals_audit", [], fundamentals_out, "skipped because no non-price factors are configured"))
    elif fundamentals_file is None or not fundamentals_file.exists():
        steps.append(AuditStep("fundamentals_audit", [], fundamentals_out, f"fundamentals file not found: {fundamentals_file}"))
    else:
        steps.append(AuditStep("fundamentals_audit", script_command("run_fundamentals_audit.py", fundamentals_out, supports_synthetic=False), fundamentals_out))

    coverage_out = base_out_dir / "factor_coverage_audit"
    if args.skip_factor_coverage_audit:
        steps.append(AuditStep("factor_coverage_audit", [], coverage_out, "disabled by --skip-factor-coverage-audit"))
    else:
        steps.append(AuditStep("factor_coverage_audit", script_command("run_factor_coverage_audit.py", coverage_out), coverage_out))

    diagnostics_out = base_out_dir / "factor_diagnostics"
    if args.skip_factor_diagnostics:
        steps.append(AuditStep("factor_diagnostics", [], diagnostics_out, "disabled by --skip-factor-diagnostics"))
    else:
        command = script_command("run_factor_diagnostics.py", diagnostics_out)
        command.extend(
            [
                "--horizon-days",
                str(args.horizon_days),
                "--quantile",
                str(args.quantile),
                "--train-start",
                str(args.train_start),
                "--train-end",
                str(args.train_end),
                "--test-start",
                str(args.test_start),
                "--top-k",
                str(args.top_k),
                "--min-ic-drop",
                str(args.min_ic_drop),
                "--min-hit-rate-drop",
                str(args.min_hit_rate_drop),
                "--min-validation-observations",
                str(args.min_validation_observations),
            ]
        )
        if args.test_end:
            command.extend(["--test-end", str(args.test_end)])
        steps.append(AuditStep("factor_diagnostics", command, diagnostics_out))

    return steps


def run_step(step: AuditStep) -> dict[str, Any]:
    record: dict[str, Any] = {
        "step": step.name,
        "status": "skipped" if step.skip_reason else "pending",
        "reason": step.skip_reason or "",
        "command": command_to_string(step.command),
        "out_dir": str(step.out_dir),
        "returncode": "",
        "elapsed_seconds": "",
        "stdout_file": "",
        "stderr_file": "",
    }
    if step.skip_reason:
        return record

    step.out_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = step.out_dir / "stdout.txt"
    stderr_path = step.out_dir / "stderr.txt"
    started = time.perf_counter()
    completed = subprocess.run(step.command, cwd=PROJECT_ROOT, capture_output=True, text=True)
    elapsed = time.perf_counter() - started
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")

    record.update(
        {
            "status": "passed" if completed.returncode == 0 else "failed",
            "returncode": completed.returncode,
            "elapsed_seconds": round(elapsed, 3),
            "stdout_file": str(stdout_path),
            "stderr_file": str(stderr_path),
        }
    )
    return record


def command_to_string(command: list[str]) -> str:
    return " ".join(command)


def save_manifest(records: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "manifest.csv"
    json_path = out_dir / "manifest.json"
    fieldnames = [
        "step",
        "status",
        "reason",
        "command",
        "out_dir",
        "returncode",
        "elapsed_seconds",
        "stdout_file",
        "stderr_file",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return csv_path, json_path


def read_one_row_csv(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    if frame.empty:
        return None
    return frame.iloc[0].to_dict()


def numeric_value(row: dict[str, Any] | None, key: str) -> float | None:
    if row is None or key not in row:
        return None
    value = pd.to_numeric(pd.Series([row[key]]), errors="coerce").iloc[0]
    return None if pd.isna(value) else float(value)


def text_value(row: dict[str, Any] | None, key: str) -> str:
    if row is None or key not in row or pd.isna(row[key]):
        return ""
    return str(row[key])


def bool_value(row: dict[str, Any] | None, key: str) -> bool | None:
    if row is None or key not in row or pd.isna(row[key]):
        return None
    value = row[key]
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def add_check(
    rows: list[dict[str, Any]],
    area: str,
    check: str,
    status: str,
    value: Any,
    threshold: str,
    detail: str,
) -> None:
    severity = STATUS_SEVERITY.get(status, 0)
    rows.append(
        {
            "area": area,
            "check": check,
            "status": status,
            "severity": severity,
            "value": value,
            "threshold": threshold,
            "detail": detail,
        }
    )


def build_research_audit_summary(records: list[dict[str, Any]], out_dir: Path, config: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    record_by_step = {str(record["step"]): record for record in records}
    top_n = int((config.get("strategy", {}) or {}).get("top_n", 20))
    thresholds = load_audit_thresholds(config)
    min_latest_eligible = threshold_int_or_default(thresholds, "min_latest_eligible_names", top_n)
    min_average_eligible = threshold_int_or_default(thresholds, "min_average_eligible_names", top_n)
    min_latest_scored = threshold_int_or_default(thresholds, "min_latest_scored_names", top_n)

    for record in records:
        status = str(record.get("status", ""))
        if status == "failed":
            add_check(
                rows,
                "workflow",
                f"{record['step']} completed",
                "fail",
                record.get("returncode", ""),
                "returncode == 0",
                f"Step failed. See {record.get('stderr_file', '')}",
            )
        elif status == "skipped":
            reason = str(record.get("reason", ""))
            skipped_status = "info" if "synthetic data" in reason or "no non-price factors" in reason else "warn"
            add_check(rows, "workflow", f"{record['step']} skipped", skipped_status, "skipped", "", reason)
        elif status == "passed":
            add_check(rows, "workflow", f"{record['step']} completed", "pass", "passed", "returncode == 0", "")

    data_summary = read_one_row_csv(out_dir / "data_audit" / "summary.csv")
    if record_by_step.get("data_audit", {}).get("status") == "passed" and data_summary is not None:
        missing_prices = numeric_value(data_summary, "price_files_missing")
        coverage = numeric_value(data_summary, "avg_symbol_coverage_ratio")
        below_90 = numeric_value(data_summary, "symbols_below_90pct_coverage")
        status_overlap = numeric_value(data_summary, "status_symbol_overlap_ratio")
        add_check(
            rows,
            "data",
            "missing price files",
            "pass" if missing_prices == 0 else "fail",
            missing_prices,
            "0",
            "Every expected stock and benchmark should have a local price CSV.",
        )
        add_check(
            rows,
            "data",
            "average price coverage",
            coverage_status(
                coverage,
                warn=threshold_float(thresholds, "price_coverage_warn"),
                fail=threshold_float(thresholds, "price_coverage_fail"),
            ),
            coverage,
            threshold_label("<", thresholds, "price_coverage_warn", "price_coverage_fail"),
            f"{below_90 or 0:.0f} symbols are below 90% date coverage.",
        )
        if status_overlap is not None:
            add_check(
                rows,
                "data",
                "daily status symbol overlap",
                coverage_status(
                    status_overlap,
                    warn=threshold_float(thresholds, "daily_status_symbol_overlap_warn"),
                    fail=threshold_float(thresholds, "daily_status_symbol_overlap_fail"),
                ),
                status_overlap,
                threshold_label("<", thresholds, "daily_status_symbol_overlap_warn", "daily_status_symbol_overlap_fail"),
                "Daily status should cover the same symbol universe as prices.",
            )

    eligibility_summary = read_one_row_csv(out_dir / "eligibility_audit" / "summary.csv")
    if record_by_step.get("eligibility_audit", {}).get("status") == "passed" and eligibility_summary is not None:
        latest_eligible = numeric_value(eligibility_summary, "latest_eligible")
        avg_eligible = numeric_value(eligibility_summary, "avg_eligible")
        min_eligible = numeric_value(eligibility_summary, "min_eligible")
        add_check(
            rows,
            "eligibility",
            "latest eligible names",
            "pass" if latest_eligible is not None and latest_eligible >= min_latest_eligible else "fail",
            latest_eligible,
            f">= {min_latest_eligible}",
            "Latest candidate pool should be large enough to fill the requested portfolio.",
        )
        add_check(
            rows,
            "eligibility",
            "average eligible names",
            "pass" if avg_eligible is not None and avg_eligible >= min_average_eligible else "warn",
            avg_eligible,
            f">= {min_average_eligible}",
            "Low average eligibility can indicate excessive filters or incomplete status/PIT data.",
        )
        add_check(
            rows,
            "eligibility",
            "minimum eligible names",
            "warn" if min_eligible == 0 else "pass",
            min_eligible,
            "> 0 after warmup",
            "Zero early values can be normal during the min_history warmup; persistent zeros need investigation.",
        )

    fundamentals_summary = read_one_row_csv(out_dir / "fundamentals_audit" / "summary.csv")
    if record_by_step.get("fundamentals_audit", {}).get("status") == "passed" and fundamentals_summary is not None:
        announce_present = bool_value(fundamentals_summary, "announce_column_present")
        missing_announce_ratio = numeric_value(fundamentals_summary, "missing_announce_date_ratio")
        missing_configured = numeric_value(fundamentals_summary, "configured_fundamental_factors_missing")
        overlap = numeric_value(fundamentals_summary, "expected_symbol_overlap_ratio")
        add_check(
            rows,
            "fundamentals",
            "announce date column",
            "pass" if announce_present else "fail",
            announce_present,
            "present",
            "Financial factors need AnnounceDate to avoid look-ahead bias.",
        )
        add_check(
            rows,
            "fundamentals",
            "missing announce date ratio",
            "pass"
            if missing_announce_ratio == 0
            else ratio_status(
                missing_announce_ratio,
                warn=threshold_float(thresholds, "fundamentals_missing_announce_warn"),
                fail=threshold_float(thresholds, "fundamentals_missing_announce_fail"),
            ),
            missing_announce_ratio,
            threshold_label(">", thresholds, "fundamentals_missing_announce_warn", "fundamentals_missing_announce_fail"),
            "Rows missing AnnounceDate fall back to report date and can introduce look-ahead bias.",
        )
        add_check(
            rows,
            "fundamentals",
            "missing configured fundamental factors",
            "pass" if missing_configured == 0 else "fail",
            missing_configured,
            "0",
            text_value(fundamentals_summary, "missing_configured_fundamental_factor_names"),
        )
        add_check(
            rows,
            "fundamentals",
            "expected symbol overlap",
            coverage_status(
                overlap,
                warn=threshold_float(thresholds, "fundamentals_symbol_overlap_warn"),
                fail=threshold_float(thresholds, "fundamentals_symbol_overlap_fail"),
            ),
            overlap,
            threshold_label("<", thresholds, "fundamentals_symbol_overlap_warn", "fundamentals_symbol_overlap_fail"),
            "Fundamental coverage should match the configured universe.",
        )

    coverage_summary = read_one_row_csv(out_dir / "factor_coverage_audit" / "summary.csv")
    if record_by_step.get("factor_coverage_audit", {}).get("status") == "passed" and coverage_summary is not None:
        missing_factors = numeric_value(coverage_summary, "missing_factors")
        avg_factor_coverage = numeric_value(coverage_summary, "avg_factor_coverage_ratio")
        min_factor_coverage = numeric_value(coverage_summary, "min_factor_coverage_ratio")
        latest_scored = numeric_value(coverage_summary, "latest_scored_symbols")
        add_check(
            rows,
            "factor_coverage",
            "missing configured factors",
            "pass" if missing_factors == 0 else "fail",
            missing_factors,
            "0",
            text_value(coverage_summary, "missing_factor_names"),
        )
        add_check(
            rows,
            "factor_coverage",
            "average factor coverage",
            coverage_status(
                avg_factor_coverage,
                warn=threshold_float(thresholds, "factor_coverage_avg_warn"),
                fail=threshold_float(thresholds, "factor_coverage_avg_fail"),
            ),
            avg_factor_coverage,
            threshold_label("<", thresholds, "factor_coverage_avg_warn", "factor_coverage_avg_fail"),
            f"Worst factor: {text_value(coverage_summary, 'worst_factor')}",
        )
        add_check(
            rows,
            "factor_coverage",
            "minimum factor coverage",
            coverage_status(
                min_factor_coverage,
                warn=threshold_float(thresholds, "factor_coverage_min_warn"),
                fail=threshold_float(thresholds, "factor_coverage_min_fail"),
            ),
            min_factor_coverage,
            threshold_label("<", thresholds, "factor_coverage_min_warn", "factor_coverage_min_fail"),
            "A low minimum means at least one configured factor has sparse eligible-universe coverage.",
        )
        add_check(
            rows,
            "factor_coverage",
            "latest scored names",
            "pass" if latest_scored is not None and latest_scored >= min_latest_scored else "fail",
            latest_scored,
            f">= {min_latest_scored}",
            "Latest scored pool should be large enough after factor availability filters.",
        )

    diagnostics_summary = read_one_row_csv(out_dir / "factor_diagnostics" / "factor_summary.csv")
    unstable_path = out_dir / "factor_diagnostics" / "unstable_factors.csv"
    if record_by_step.get("factor_diagnostics", {}).get("status") == "passed":
        observations = numeric_value(diagnostics_summary, "observations")
        add_check(
            rows,
            "factor_diagnostics",
            "factor observations",
            "pass" if observations is not None and observations > 0 else "fail",
            observations,
            "> 0",
            "At least one configured factor should produce diagnostic observations.",
        )
        if unstable_path.exists():
            unstable = pd.read_csv(unstable_path)
            high_risk_score = int(thresholds.get("unstable_factor_high_risk_score", 3))
            max_high_risk = int(thresholds.get("max_high_risk_unstable_factors", 0))
            risk_scores = pd.to_numeric(unstable["risk_score"], errors="coerce").fillna(0) if "risk_score" in unstable else pd.Series(dtype=float)
            high_risk = int((risk_scores >= high_risk_score).sum()) if not unstable.empty else 0
            worst = ""
            if not unstable.empty:
                worst = "; ".join(unstable.head(5)["factor"].astype(str).tolist())
            add_check(
                rows,
                "factor_diagnostics",
                "high-risk unstable factors",
                "warn" if high_risk > max_high_risk else "pass",
                high_risk,
                f"<= {max_high_risk} with risk_score >= {high_risk_score}",
                worst,
            )

    summary = pd.DataFrame(rows, columns=["area", "check", "status", "severity", "value", "threshold", "detail"])
    if summary.empty:
        return summary
    summary["_area_order"] = summary["area"].map(AREA_ORDER).fillna(99)
    summary = summary.sort_values(["severity", "_area_order", "area", "check"], ascending=[False, True, True, True])
    return summary.drop(columns=["_area_order"]).reset_index(drop=True)


def coverage_status(value: float | None, warn: float, fail: float) -> str:
    if value is None:
        return "warn"
    if value < fail:
        return "fail"
    if value < warn:
        return "warn"
    return "pass"


def ratio_status(value: float | None, warn: float, fail: float) -> str:
    if value is None:
        return "warn"
    if value > fail:
        return "fail"
    if value > warn:
        return "warn"
    return "pass"


def threshold_label(direction: str, thresholds: dict[str, Any], warn_key: str, fail_key: str) -> str:
    return f"warn {direction} {thresholds[warn_key]}, fail {direction} {thresholds[fail_key]}"


def save_research_audit_report(summary: pd.DataFrame, out_dir: Path) -> tuple[Path, Path]:
    summary_path = out_dir / "research_audit_summary.csv"
    report_path = out_dir / "research_audit_report.md"
    summary.to_csv(summary_path, index=False)
    report_path.write_text(render_research_audit_report(summary), encoding="utf-8")
    return summary_path, report_path


def render_research_audit_report(summary: pd.DataFrame) -> str:
    counts = summary["status"].value_counts().to_dict() if not summary.empty else {}
    lines = [
        "# A-Share Research Audit Report",
        "",
        "## Status Overview",
        "",
        f"- pass: {int(counts.get('pass', 0))}",
        f"- warn: {int(counts.get('warn', 0))}",
        f"- fail: {int(counts.get('fail', 0))}",
        f"- info: {int(counts.get('info', 0))}",
        "",
        "## Priority Findings",
        "",
    ]
    action_rows = summary.loc[summary["status"].isin(["fail", "warn"])] if not summary.empty else pd.DataFrame()
    if action_rows.empty:
        lines.append("- No fail/warn findings were flagged by the automated audit.")
    else:
        for _, row in action_rows.head(12).iterrows():
            lines.append(f"- [{row['status']}] {row['area']} / {row['check']}: {row['detail']}")
    lines.extend(
        [
            "",
            "## Checks",
            "",
            "| Area | Check | Status | Severity | Value | Threshold | Detail |",
            "|---|---|---|---:|---|---|---|",
        ]
    )
    for _, row in summary.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    escape_markdown_cell(row["area"]),
                    escape_markdown_cell(row["check"]),
                    escape_markdown_cell(row["status"]),
                    escape_markdown_cell(row.get("severity", "")),
                    escape_markdown_cell(row["value"]),
                    escape_markdown_cell(row["threshold"]),
                    escape_markdown_cell(row["detail"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Real Data Onboarding Checklist",
            "",
            "- Price CSVs: every universe member and benchmark has adjusted OHLCV/amount history over the intended backtest window.",
            "- Daily status: point-in-time LimitUp, LimitDown, IsST, Paused fields cover the same dates and symbols as prices.",
            "- PIT universe: historical constituent snapshots or membership intervals are normalized and enabled in `universe.pit_file`.",
            "- Fundamentals: every configured accounting factor has report date, ticker, AnnounceDate, and enough symbol/date coverage.",
            "- Valuation factors: daily valuation rows use `AnnounceDate=Date` and are lagged before use.",
            "- Eligibility: latest and average eligible/scored names comfortably exceed `strategy.top_n`.",
            "- Diagnostics: validation-period IC/spread and unstable factor flags are reviewed before trusting backtest performance.",
            "",
        ]
    )
    lines.extend(
        [
            "## Suggested Next Actions",
            "",
        ]
    )
    if action_rows.empty:
        lines.append("- No blocking data-quality issues were flagged by the automated audit.")
    else:
        for _, row in action_rows.head(12).iterrows():
            lines.append(f"- [{row['status']}] {row['area']} / {row['check']}: {row['detail']}")
    lines.append("")
    return "\n".join(lines)


def escape_markdown_cell(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).replace("|", "\\|").replace("\n", " ")


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    out_dir = resolve_output_dir(args.out_dir)
    steps = build_audit_steps(args, config)
    records: list[dict[str, Any]] = []

    for step in steps:
        print(f"Running {step.name}..." if not step.skip_reason else f"Skipping {step.name}: {step.skip_reason}")
        record = run_step(step)
        records.append(record)
        if record["status"] == "failed" and not args.continue_on_error:
            break

    csv_path, json_path = save_manifest(records, out_dir)
    summary = build_research_audit_summary(records, out_dir, config)
    summary_path, report_path = save_research_audit_report(summary, out_dir)
    print(f"Research audit manifest: {csv_path}")
    print(f"Research audit manifest JSON: {json_path}")
    print(f"Research audit summary: {summary_path}")
    print(f"Research audit report: {report_path}")

    failed = [record for record in records if record["status"] == "failed"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
