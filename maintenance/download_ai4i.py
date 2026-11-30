"""Download the AI4I 2020 Predictive Maintenance dataset to data/ai4i2020.csv.

Source: UCI Machine Learning Repository, dataset 601 (CC BY 4.0), S. Matzka (2020).
Falls back to a public GitHub copy if UCI is unreachable.
Run:  python maintenance/download_ai4i.py
"""
import io
import urllib.request
import zipfile
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "data" / "ai4i2020.csv"
UCI = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
MIRROR = ("https://raw.githubusercontent.com/lingchenlijing/"
          "AI4I-2020-Predictive-Maintenance-Dataset/master/data/ai4i2020.csv")


def main():
    DEST.parent.mkdir(exist_ok=True)
    try:
        raw = urllib.request.urlopen(UCI, timeout=30).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            DEST.write_bytes(z.read("ai4i2020.csv"))
        print("Downloaded from UCI ->", DEST)
    except Exception as e:  # noqa: BLE001
        print("UCI failed (", e, "), using GitHub mirror")
        DEST.write_bytes(urllib.request.urlopen(MIRROR, timeout=30).read())
        print("Downloaded from mirror ->", DEST)


if __name__ == "__main__":
    main()
