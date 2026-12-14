"""Group voltage responses by pulse width and SOC."""
import os
from pathlib import Path

import pandas as pd


def collect(material):
    data = Path(__file__).resolve().parents[2] / "Data"
    output = data / "step3_complete" / material
    output.mkdir(parents=True, exist_ok=True)
    frames = []
    for path in sorted((data / "step2_complete" / material).glob("LFP_*.xlsx")):
        frame = pd.read_excel(path, engine="openpyxl")
        frame["random_soc"] = "-" not in path.stem.split("_")[6]
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No voltage samples for {material}. Run step 2 first.")
    for width, rows in pd.concat(frames, ignore_index=True).groupby("width_ms"):
        random = rows["random_soc"]
        rows = rows.drop(columns=["random_soc", "width_ms"])
        path = output / f"LFP_{material.split()[0]}_W_{int(width)}.xlsx"
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            rows.to_excel(writer, sheet_name="SOC ALL", index=False)
            rows.loc[random].to_excel(writer, sheet_name="SOC TEST RANDOM", index=False)
            for level in range(5, 91, 5):
                subset = rows.loc[~random & (rows["SOC"] == level)]
                subset.to_excel(writer, sheet_name=f"SOC{level}", index=False)


if __name__ == "__main__":
    material = os.environ.get("LFP_FORMAT", "20Ah LFP")
    if material not in ("20Ah LFP", "35Ah LFP", "68Ah LFP"):
        raise ValueError(f"Unknown cell format: {material}")
    collect(material)
