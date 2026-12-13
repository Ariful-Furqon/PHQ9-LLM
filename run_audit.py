# Run the dataset audit (not part of the article) in order: download -> audit -> leakage -> screening/transfer -> controls.
import runpy
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

for name in ("01_download_data", "audit/02_audit_datasets", "audit/03_leakage_replication",
             "audit/04_screening_transfer", "audit/05_controls"):
    print(f"\n########## {name} ##########")
    runpy.run_path(str(SCRIPTS / f"{name}.py"), run_name="__main__")
