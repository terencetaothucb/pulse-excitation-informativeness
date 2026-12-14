"""Extract each LFP workstep sheet once, retaining the original input files."""
import os
from pathlib import Path
import re
from io import BytesIO
from posixpath import normpath, join
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from openpyxl import Workbook, load_workbook


def workbook_signature(path):
    """Compare the member names, uncompressed lengths and CRCs in the Excel ZIP."""
    with ZipFile(path) as book:
        return sorted((entry.filename, entry.file_size, entry.CRC) for entry in book.infolist())


def first_parts(folder):
    seen = {}
    for path in sorted(folder.glob("LFP_*_Part_1-*.xlsx")):
        name = re.sub(r"\(\d+\)\.xlsx$", ".xlsx", path.name)
        if name in seen:
            if workbook_signature(path) != workbook_signature(seen[name]):
                raise ValueError(f"Conflicting copies: {path} and {seen[name]}")
            continue
        seen[name] = path
    if not seen:
        raise FileNotFoundError(f"No LFP first-part workbooks in {folder}")
    return seen


def extract(source, destination):
    # Skip the large time-series sheets.
    compact = BytesIO()
    with ZipFile(source) as raw, ZipFile(compact, "w") as subset:
        sheets = ET.fromstring(raw.read("xl/workbook.xml"))
        sheet = sheets.find(".//{*}sheet[@name='工步层']")
        if sheet is None:
            raise ValueError(f"Missing workstep sheet in {source}")
        sheet_id = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        rels = ET.fromstring(raw.read("xl/_rels/workbook.xml.rels"))
        target = rels.find(f"{{*}}Relationship[@Id='{sheet_id}']").attrib["Target"]
        worksteps = normpath(join("xl", target)).lstrip("/")
        for name in raw.namelist():
            if name.startswith("xl/worksheets/") and name != worksteps:
                continue
            subset.writestr(name, raw.read(name))
    compact.seek(0)
    book = load_workbook(compact, read_only=True, data_only=True, keep_links=False)
    try:
        output = Workbook(write_only=True)
        target = output.create_sheet("worksteps")
        for row in book["工步层"].values:
            target.append(row)
        output.save(destination)
    finally:
        book.close()


if __name__ == "__main__":
    material = os.environ.get("LFP_FORMAT", "20Ah LFP")
    if material not in ("20Ah LFP", "35Ah LFP", "68Ah LFP"):
        raise ValueError("LFP_FORMAT must be 20Ah LFP, 35Ah LFP or 68Ah LFP")
    data = Path(__file__).resolve().parents[2] / "Data"
    raw_root = Path(os.environ.get("LFP_RAW_ROOT", data / "01_RawData_LFP"))
    files = first_parts(raw_root / material)
    folder = data / "step1" / material
    folder.mkdir(parents=True, exist_ok=True)
    for i, (name, path) in enumerate(files.items(), 1):
        print(f"{i}/{len(files)} {name}")
        extract(path, folder / name)
