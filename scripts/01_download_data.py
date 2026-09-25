# Download all datasets into data/ and verify them against checksums.csv.
#
# checksums.csv (tracked in the repository) holds the SHA-256 of every file
# analysed in the paper. A mismatch means the source has changed since then,
# for example a new upload to the Mendeley record, and results may differ.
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
       for year, names in (("2005", ["DPQ_D", "DEMO_D"]), ("2007", ["DPQ_E", "DEMO_E"]),
                           ("2009", ["DPQ_F", "DEMO_F"]), ("2011", ["DPQ_G", "DEMO_G"]),
                           ("2013", ["DPQ_H", "DEMO_H"]), ("2015", ["DPQ_I", "DEMO_I"]),
                           ("2017", ["DPQ_J", "DEMO_J", "SLQ_J"]),
                           ("2021", ["DPQ_L", "DEMO_L", "SLQ_L"]))
       for name in names},
    "figshare_mexico.csv": "https://ndownloader.figshare.com/files/12990629",
    "figshare_bangladesh_depression.csv": "https://ndownloader.figshare.com/files/46172343",
}


def main():
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    with open(ROOT / "checksums.csv", newline="") as f:
        expected = {row["file"]: row["sha256"] for row in csv.DictReader(f)}

    mismatched = []
    for name, url in SOURCES.items():
        path = data / name
        if not path.exists():
            print(f"downloading {name}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as r:
                path.write_bytes(r.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected.get(name):
            mismatched.append(name)

    if mismatched:
        print("WARNING: checksum differs from the files analysed in the paper: "
              + ", ".join(mismatched))
    print(f"{len(SOURCES)} files ready in {data}")


if __name__ == "__main__":
    main()
