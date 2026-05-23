from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from home_loan_default_prediction.plotting import plot_target_distribution


def parse_args():
    parser = argparse.ArgumentParser(description="Audit the home-loan dataset.")
    parser.add_argument("--data", default="data/raw/loan_data.csv", help="Path to loan_data.csv")
    parser.add_argument("--output-dir", default="outputs", help="Directory for generated outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Could not find {data_path}. Place the full file at data/raw/loan_data.csv "
            "or pass --data data/sample/loan_data_sample.csv for a smoke test."
        )

    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    reports_dir = output_dir / "reports"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    missing = df.isna().mean().sort_values(ascending=False)
    target_counts = df["TARGET"].value_counts(dropna=False).sort_index()
    target_pct = (df["TARGET"].value_counts(normalize=True).sort_index() * 100).round(2)

    pd.DataFrame({"count": target_counts, "percent": target_pct}).to_csv(
        tables_dir / "target_distribution.csv"
    )
    pd.DataFrame({
        "missing_fraction": missing,
        "missing_percent": (missing * 100).round(2),
    }).to_csv(tables_dir / "missing_value_summary.csv")

    plot_target_distribution(target_counts, figures_dir / "target_distribution.png")

    report = f"""# Loan Dataset Audit

Data file: `{data_path}`

- Rows: {len(df):,}
- Columns: {df.shape[1]:,}
- Duplicate full rows: {int(df.duplicated().sum()):,}
- Default rate (`TARGET=1`): {float(target_pct.get(1, 0)):.2f}%
- Non-default rate (`TARGET=0`): {float(target_pct.get(0, 0)):.2f}%

## Top missing columns

{pd.DataFrame({'missing_percent': (missing.head(20) * 100).round(2)}).to_markdown()}
"""
    (reports_dir / "loan_data_audit.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
