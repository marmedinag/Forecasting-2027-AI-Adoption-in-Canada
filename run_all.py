"""Reproduce the AI adoption analysis from the repository's cached inputs.

Run with: python run_all.py
"""

import csv
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent

RAW_FILES = (
    "Raw_2024.csv",
    "Raw_2025.csv",
    "Raw_2026.csv",
    "Raw_Q3_2026_Canada.csv",
    "gdp_canada_2025.csv",
    "2024_SML.csv",
)

# Each entry specifies a script and the principal files it must regenerate.
# Diagnostics reporting only to the console have no required output files.
STEPS = (
    ("01_data_preparation.py", ("data/processed/Combined_2024_2026.csv",)),
    ("02_data_preparation.py", ("data/processed/clean_ai_adoption.csv",)),
    ("diagnostics/check_missing_480.py", ()),
    ("03_eda.py", ("outputs/figures/eda_histogram.png", "outputs/figures/eda_boxplot_year.png")),
    ("04_model_selection.py", ()),
    ("05_predict_canada_2027.py", ("outputs/tables/canada_2027_predictions.csv",)),
    ("diagnostics/check_overfitting.py", ()),
    ("diagnostics/diagnostics_and_baseline.py", ("outputs/tables/industry_2027_confidence_intervals.csv",)),
    ("diagnostics/temporal_validation.py", ()),  # legacy exploratory diagnostics
    ("diagnostics/temporal_validation_matched.py", (
        "outputs/tables/temporal_validation_matched_metrics.csv",
        "outputs/tables/temporal_validation_matched_predictions.csv",
    )),
    ("06_market_sizing.py", ("outputs/tables/canada_2027_market_sizing.csv",)),
    ("07_summary_and_charts.py", (
        "outputs/figures/chart1_distribution_histogram.png",
        "outputs/figures/chart2_adoption_by_year.png",
        "outputs/figures/chart4_canada_benchmark.png",
    )),
    ("08_build_us_tech_dependency.py", ("data/processed/us_tech_dependency_by_naics.csv",)),
    ("09_merge_and_strategy.py", (
        "outputs/tables/canada_2027_strategy_with_us_dep.csv",
        "outputs/figures/canada_ai_vs_us_dependency.png",
    )),
    ("10_q3_validation_canada.py", ("outputs/tables/canada_2027_q3_validation.csv",)),
    ("11_paper_outputs.py", (
        "outputs/tables/table3_industry_prioritization.csv",
        "outputs/tables/table3_industry_prioritization.tsv",
        "outputs/tables/table3_industry_prioritization.md",
        "outputs/figures/figure_A5_strategic_matrix.png",
    )),
)

ROW_CHECKS = {
    "data/processed/clean_ai_adoption.csv": 478,
    "outputs/tables/canada_2027_predictions.csv": 160,
}


def fingerprint(path):
    """Detect whether an existing output was rewritten by this run."""
    if not path.is_file():
        return None
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def check_output(relative, previous):
    path = ROOT / relative
    current = fingerprint(path)
    if current is None or current[1] == 0:
        raise RuntimeError(f"Missing or empty output: {relative}")
    if current == previous:
        raise RuntimeError(f"Output was not regenerated: {relative}")
    if relative in ROW_CHECKS:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if relative == "data/processed/clean_ai_adoption.csv":
                keys = [(r["province"], r["industry"], r["year"]) for r in reader]
                count = len(keys)
                if len(set(keys)) != count:
                    raise RuntimeError(f"Duplicate province-industry-year keys: {relative}")
            else:
                count = sum(1 for _ in reader)
        expected = ROW_CHECKS[relative]
        if count != expected:
            raise RuntimeError(f"{relative}: expected {expected} rows, found {count}")
        return f"[CHECK] {relative}: {count} rows"
    return f"[CHECK] {relative}: regenerated"


def main():
    for folder in ("data/processed", "outputs/tables", "outputs/figures"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)

    # Use the same interpreter as the launcher (including an active virtualenv).
    # Noninteractive plotting prevents plt.show() from blocking the pipeline.
    env = os.environ.copy()
    env.update(MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    log_path = ROOT / "outputs" / "run_all.log"
    with log_path.open("w", encoding="utf-8") as log:
        def emit(message):
            print(message, flush=True)
            log.write(message + "\n")
            log.flush()

        emit(f"AI adoption reproduction | {datetime.now(timezone.utc).isoformat()}")
        emit(f"Python: {sys.version.split()[0]} | {sys.executable}")
        emit(f"Repository: {ROOT}")
        try:
            missing = [f"data/raw/{name}" for name in RAW_FILES
                       if not (ROOT / "data/raw" / name).is_file()
                       or (ROOT / "data/raw" / name).stat().st_size == 0]
            missing += [f"scripts/{name}" for name, _ in STEPS
                        if not (ROOT / "scripts" / name).is_file()]
            if missing:
                raise RuntimeError("Required files missing or empty:\n  " + "\n  ".join(missing))

            for i, (name, outputs) in enumerate(STEPS, 1):
                emit(f"\n[{i}/{len(STEPS)}] scripts/{name}")
                before = {relative: fingerprint(ROOT / relative) for relative in outputs}
                with subprocess.Popen(
                    [sys.executable, "-u", str(ROOT / "scripts" / name)],
                    cwd=ROOT, env=env, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                ) as process:
                    for line in process.stdout:
                        emit(line.rstrip("\r\n"))
                    status = process.wait()
                if status != 0:
                    raise RuntimeError(f"scripts/{name} exited with code {status}")
                for relative in outputs:
                    emit(check_output(relative, before[relative]))
                emit(f"[OK] {name}")

        except (OSError, RuntimeError, ValueError, KeyError, csv.Error) as error:
            emit(f"\n[FAILED] {error}")
            emit(f"See log: {log_path}")
            return 1
        except KeyboardInterrupt:
            emit("\n[STOPPED] Interrupted by user.")
            return 130

        emit(f"\nPIPELINE COMPLETE: {len(STEPS)}/{len(STEPS)} scripts executed successfully.")
        emit("Principal output files were regenerated; panel and prediction row counts passed.")
        emit("Compare the numerical results in the log and output tables with the paper.")
        emit(f"Log: {log_path}")
    return 0


if __name__ == "__main__":
    # Preserve UTF-8 text when running in a Windows console or redirected stream.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
