# Download all datasets into data/ and record SHA-256 checksums in data/MANIFEST.csv.
import csv
import hashlib
import urllib.request

from _common import ROOT

MENDELEY = "https://data.mendeley.com/public-files/datasets/kkzjk253cy/files/{}/file_downloaded"
NHANES = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{}/DataFiles/{}.xpt"

SOURCES = {
    "mendeley_v1.xlsx": MENDELEY.format("deb10e79-f809-43da-b0a0-fa3102ed2a02"),
    "mendeley_v2.csv": MENDELEY.format("0022c513-b8a7-4b17-940a-69106bca32ea"),
    "mendeley_v3.csv": MENDELEY.format("2746a504-4019-4548-83e4-f7ee94a32946"),
    "mendeley_v4.csv": MENDELEY.format("1f6d398b-1c17-4bef-85bd-237d73b4c891"),
    "mendeley_v5.csv": MENDELEY.format("9cef8428-3ca8-41c8-93db-7bd4e8855add"),
    **{f"{name}.xpt": NHANES.format(year, name)
       for year, names in (("2017", ["DPQ_J", "DEMO_J", "SLQ_J"]),
                           ("2021", ["DPQ_L", "DEMO_L", "SLQ_L"]))
       for name in names},
}


def main():
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    rows = []
    for name, url in SOURCES.items():
        path = data / name
        if not path.exists():
            print(f"downloading {name}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as r:
                path.write_bytes(r.read())
        rows.append({"file": name, "bytes": path.stat().st_size,
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "url": url})
    with open(data / "MANIFEST.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} files ready in {data}")


if __name__ == "__main__":
    main()
