"""Wrapper linking frozen Stage 2 phenotype and fetal growth rules with SHA-256 verification."""

import hashlib
import json
from pathlib import Path
import pandas as pd

from growth_rules_s2_v1 import apply_growth
from label_rules_s2_v1 import refine


HERE = Path(__file__).resolve().parent

HASHES = {
    "label_rules_s2_v1.py": "f52a039a11d0f658c50452ed360c7d9009efd2b9d4d187ff5ca08fae6113db8c",
    "growth_rules_s2_v1.py": "e2f433ec26ee1ea1156d6bf380dc2ab7ad7a40c693374118265cc5085b5cd9f1",
}


def verify_rule_hashes() -> None:
    for name, expected in HASHES.items():
        digest = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        assert digest == expected, f"Rule digest mismatch for {name}: {digest} != {expected}"


def derive(pack: Path, dynamic: pd.DataFrame, china_ref_csv: Path, ig21_ref_csv: Path) -> pd.DataFrame:
    verify_rule_hashes()
    base = pd.read_parquet(pack / "outcomes.parquet")
    feature = json.loads((pack / "feature_dictionary.json").read_text(encoding="utf-8"))
    fids = [f["feature_id"] for f in feature["dynamic"]["features"]]
    out = refine(base, dynamic, fids)
    out = apply_growth(out, pd.read_csv(china_ref_csv), pd.read_csv(ig21_ref_csv))
    return out
