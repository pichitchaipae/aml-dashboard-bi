from pathlib import Path

import pandas as pd


def main() -> None:
    parquet_path = Path(__file__).resolve().parent / "data" / "alert_table.parquet"

    df = pd.read_parquet(parquet_path)

    total_rows, total_cols = df.shape
    laundering_count = int((df["Is Laundering"] == 1).sum())
    risk_min = df["Risk Score"].min()
    risk_max = df["Risk Score"].max()

    print(f"File: {parquet_path}")
    print(f"Shape: ({total_rows}, {total_cols})")
    print(f"Is Laundering == 1: {laundering_count}")
    print(f"Risk Score min: {risk_min}")
    print(f"Risk Score max: {risk_max}")


if __name__ == "__main__":
    main()