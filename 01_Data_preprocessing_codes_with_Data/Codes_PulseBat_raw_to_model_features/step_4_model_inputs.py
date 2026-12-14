"""Build or verify the LFP model tables from the complete bipolar sequences."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TABLES = Path(__file__).resolve().parents[1] / "Data_Model_Input_Feature_Tables"
RATES = ("0.5C", "1C", "1.5C", "2C", "2.5C")
WIDTHS = (30, 50, 70, 100, 300, 500, 700, 1000, 3000, 5000)
VOLTAGES = [f"U{i}" for i in range(1, 42)]
COLUMNS = ["Qn", "Q", "SOH", "SOC", *VOLTAGES]


def model_table(frame):
    """Average the magnitudes of the two baseline shifts at each C-rate (V)."""
    data = frame.loc[:, COLUMNS].dropna().copy()
    for offset, rate in enumerate(RATES):
        start = 1 + 8 * offset
        before, middle, after = (data[f"U{start + i}"] for i in (0, 4, 8))
        data[f"Fai_{rate}"] = ((middle - before).abs() + (after - middle).abs()) / 2
    return data


def process(path, output):
    count = 0
    with pd.ExcelFile(path, engine="openpyxl") as book:
        sheets = {}
        for name in book.sheet_names:
            frame = book.parse(name)
            table = model_table(frame)
            if output is None:
                if list(table.columns) != list(frame.columns) or len(table) != len(frame):
                    raise ValueError(f"Unexpected columns or missing data in {path}, {name}")
                np.testing.assert_allclose(
                    table.iloc[:, -5:].to_numpy(dtype=float),
                    frame.iloc[:, -5:].to_numpy(dtype=float),
                    atol=1e-10, rtol=0, err_msg=f"{path}, {name}",
                )
            sheets[name] = table
            count += len(table) * len(RATES)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            for name, table in sheets.items():
                table.to_excel(writer, sheet_name=name, index=False)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check the distributed tables without writing files.")
    parser.add_argument("--format", choices=("20Ah", "35Ah", "68Ah"), dest="capacity")
    args = parser.parse_args()
    total = 0
    for capacity in ([args.capacity] if args.capacity else ["20Ah", "35Ah", "68Ah"]):
        for width in WIDTHS:
            relative = Path(f"{capacity} LFP") / f"LFP_{capacity}_W_{width}.xlsx"
            if args.verify:
                total += process(TABLES / relative, None)
            else:
                total += process(ROOT / "Data/step3_complete" / relative,
                                 ROOT / "Data/model_inputs" / relative)
    print(f"{'Verified' if args.verify else 'Wrote'} {total} feature values across all sheets.")
