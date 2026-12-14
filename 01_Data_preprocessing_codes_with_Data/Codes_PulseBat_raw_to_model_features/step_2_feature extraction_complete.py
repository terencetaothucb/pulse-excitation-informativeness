"""Extract voltage samples from each bipolar sequence."""
import os
from pathlib import Path

import pandas as pd


DATA = Path(__file__).resolve().parents[2] / "Data"
WIDTHS_MS = (30, 50, 70, 100, 300, 500, 700, 1000, 3000, 5000)
COLUMNS = ["Qn", "Q", "SOH", "SOC", "width_ms"] + [f"U{i}" for i in range(1, 42)]


def extract(path):
    parts = path.stem.split("_")
    nominal = int(parts[2])
    soc = parts[6]
    levels = range(5, 91, 5) if "-" in soc else [float(soc)]
    steps = pd.read_excel(path, engine="openpyxl").to_numpy()
    capacity = -steps[3, 16]
    for index, level in enumerate(levels):
        for pos, width in enumerate(WIDTHS_MS):
            # Two conditioning steps and ten sequences of twenty steps per SOC.
            start = 6 + 202 * index + 20 * pos
            if start >= len(steps):
                return
            voltages = [steps[start, 12]]
            for row in steps[start + 1:start + 21]:
                voltages.extend([row[10], row[12]])
            if pd.notna(voltages[0]):
                yield [nominal, capacity, capacity / nominal, level, width, *voltages]


if __name__ == "__main__":
    material = os.environ.get("LFP_FORMAT", "20Ah LFP")
    if material not in ("20Ah LFP", "35Ah LFP", "68Ah LFP"):
        raise ValueError(f"Unknown cell format: {material}")
    output = DATA / "step2_complete" / material
    output.mkdir(parents=True, exist_ok=True)
    files = sorted((DATA / "step1" / material).glob("LFP_*.xlsx"))
    if not files:
        raise FileNotFoundError(f"No workstep files for {material}. Run step 1 first.")
    for path in files:
        rows = [row + [None] * (len(COLUMNS) - len(row)) for row in extract(path)]
        pd.DataFrame(rows, columns=COLUMNS).to_excel(output / path.name, index=False)
