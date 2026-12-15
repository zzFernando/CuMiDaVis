"""Merges models/nested/*_nested.json (written by models/evaluate.py) into public/data/models/.

Run after models/evaluate.py:  python3 scripts/preprocess_models.py
One JSON per dataset; today only Liver_GSE14520_U133A has trained models.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "public" / "data" / "models"
DATASET = "Liver_GSE14520_U133A"
NAMES = ["FNN", "KMeans", "KNN", "Naive Bayes", "Random Forest", "SVM"]

metrics = {}
for name in NAMES:
    p = ROOT / "models" / "nested" / f"{name.replace(' ', '_')}_nested.json"
    if not p.exists():
        raise SystemExit(f"missing {p}; run python3 models/evaluate.py first")
    metrics[name] = json.loads(p.read_text())
OUT.mkdir(parents=True, exist_ok=True)
(OUT / f"{DATASET}.json").write_text(json.dumps(metrics, separators=(",", ":")))
ext = ROOT / "models" / "nested" / "external.json"
if ext.exists():
    (OUT / f"{DATASET}.external.json").write_text(json.dumps(json.loads(ext.read_text()), separators=(",", ":")))
print("wrote", OUT / f"{DATASET}.json")
