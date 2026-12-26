"""
Download the raw MLIT data this project uses into data/raw/.

All files come from MLIT's National Land Numerical Information service
(国土数値情報, https://nlftp.mlit.go.jp/ksj/) and are published under the
Japan Public Data License 1.0, which permits reuse with attribution.

  L01  Chika-Kouji benchmark land prices (地価公示, valued January 1), 2019-2026
  L02  Prefectural land price survey (都道府県地価調査, valued July 1),
       2015-2026 (MLIT publishes no 2014 file; 2015-2017 are shapefile-only)
       Both surveys for Kumamoto (43) and, as a comparison group for the
       fab-impact analysis, the other Kyushu prefectures: Fukuoka (40),
       Saga (41), Nagasaki (42), Oita (44), Miyazaki (45), Kagoshima (46).
  A31  Flood inundation risk zones (洪水浸水想定区域), FY2012, Kumamoto
  A33  Landslide hazard warning zones (土砂災害警戒区域), FY2018, Kumamoto
  N03  Administrative boundaries (行政区域), 2023-01-01, Kumamoto

Each archive is unpacked flat into its target folder, keeping only the files
the pipeline reads plus the KS-META metadata (which documents the column
codes). A folder counts as present only if it holds the files the pipeline
needs; archives are extracted to a temporary folder and moved into place, so
an interrupted run never leaves a half-filled folder behind.

data/reference/raw_manifest.json records the source URL, download date and
SHA-256 of every file, so the data vintage behind the published results is on
record. MLIT occasionally revises files; `--verify` reports any drift.

Usage:
  python scripts/download_data.py           # fetch whatever is missing
  python scripts/download_data.py --kumamoto-only  # skip the comparison prefectures
  python scripts/download_data.py --verify  # check local files against the manifest
"""

import argparse
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import zipfile

import requests

BASE_URL = "https://nlftp.mlit.go.jp/ksj/gml/data"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
MANIFEST_PATH = os.path.join(ROOT, "data", "reference", "raw_manifest.json")

_GEOJSON = r"\.geojson$|^KS-META-.*\.xml$"
_SHAPEFILE = r"\.(shp|shx|dbf|prj)$|^KS-META-.*\.xml$"
# File types a folder must contain to count as complete.
_NEEDS_GEOJSON = (r"\.geojson$",)
_NEEDS_SHAPEFILE = (r"\.shp$", r"\.shx$", r"\.dbf$")

KUMAMOTO = "43"
KYUSHU_CONTROLS = ["40", "41", "42", "44", "45", "46"]


def datasets(prefectures: list[str]) -> list[tuple]:
    """(url path under BASE_URL, target folder under data/raw, keep regex, required patterns)."""
    return [
        *(
            (f"L01/L01-{yy}/L01-{yy}_{pref}_GML.zip", f"chika_kouji/L01-{yy}_{pref}_GML", _GEOJSON, _NEEDS_GEOJSON)
            for pref in prefectures for yy in range(19, 27)
        ),
        *(
            (f"L02/L02-{yy}/L02-{yy}_{pref}_GML.zip", f"prefectural_survey/L02-{yy}_{pref}_GML",
             *((_SHAPEFILE, _NEEDS_SHAPEFILE) if yy < 18 else (_GEOJSON, _NEEDS_GEOJSON)))
            for pref in prefectures for yy in range(15, 27)
        ),
        ("A31/A31-12/A31-12_43_GML.zip", "hazards/A31_43_GML", _SHAPEFILE, _NEEDS_SHAPEFILE),
        ("A33/A33-18/A33-18_43_GML.zip", "hazards/A33_43_GML", _SHAPEFILE, _NEEDS_SHAPEFILE),
        ("N03/N03-2023/N03-20230101_43_GML.zip", "hazards/N03_43_GML", _GEOJSON, _NEEDS_GEOJSON),
    ]


def _is_complete(folder: str, required: tuple) -> bool:
    if not os.path.isdir(folder):
        return False
    names = os.listdir(folder)
    return all(any(re.search(pattern, n) for n in names) for pattern in required)


def _download(url: str, attempts: int = 3) -> bytes:
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.get(url, timeout=300)
            resp.raise_for_status()
            return resp.content
        except requests.RequestException:
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)


def _fetch(url_path: str, target: str, keep: str) -> int:
    content = _download(f"{BASE_URL}/{url_path}")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    staging = tempfile.mkdtemp(dir=os.path.dirname(target), prefix=".staging-")
    n = 0
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        for member in zf.infolist():
            name = os.path.basename(member.filename)
            if member.is_dir() or not re.search(keep, name):
                continue
            with zf.open(member) as src, open(os.path.join(staging, name), "wb") as dst:
                dst.write(src.read())
            n += 1
    if os.path.isdir(target):
        shutil.rmtree(target)
    os.replace(staging, target)
    return n


def _hashes(folder: str) -> dict:
    out = {}
    for name in sorted(os.listdir(folder)):
        with open(os.path.join(folder, name), "rb") as fh:
            out[name] = hashlib.sha256(fh.read()).hexdigest()
    return out


def _load_manifest() -> dict:
    if os.path.isfile(MANIFEST_PATH):
        with open(MANIFEST_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def verify(selected: list[tuple]) -> int:
    manifest = _load_manifest()
    problems = []
    for url_path, folder, _, _ in selected:
        target = os.path.join(RAW_DIR, folder)
        entry = manifest.get(folder)
        if entry is None:
            problems.append(f"{folder}: not in the manifest")
        elif not os.path.isdir(target):
            problems.append(f"{folder}: missing locally")
        elif _hashes(target) != entry["sha256"]:
            problems.append(f"{folder}: files differ from the manifest (MLIT revision or local change)")
    for p in problems:
        print("  " + p)
    print(f"{len(selected) - len(problems)} of {len(selected)} datasets match the manifest.")
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--verify", action="store_true", help="check local files against the manifest")
    parser.add_argument("--kumamoto-only", action="store_true",
                        help="skip the other Kyushu prefectures (the fab-impact comparison group)")
    args = parser.parse_args()
    selected = datasets([KUMAMOTO] if args.kumamoto_only else [KUMAMOTO, *KYUSHU_CONTROLS])
    if args.verify:
        return verify(selected)

    print(f"Source: {BASE_URL} (MLIT, Japan Public Data License 1.0)")
    manifest = _load_manifest()
    today = datetime.date.today().isoformat()
    for url_path, folder, keep, required in selected:
        target = os.path.join(RAW_DIR, folder)
        if _is_complete(target, required):
            print(f"  skip  {folder} (already present)")
            downloaded = manifest.get(folder, {}).get("downloaded", "before manifest")
        else:
            n = _fetch(url_path, target, keep)
            print(f"  saved {folder} ({n} files)")
            downloaded = today
        manifest[folder] = {"url": f"{BASE_URL}/{url_path}", "downloaded": downloaded, "sha256": _hashes(target)}

    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as fh:
        json.dump(dict(sorted(manifest.items())), fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    print(f"Manifest: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
