"""Merges the best_*_metrics.json files of models/ into public/data/models/.

Run after (re)training any model:  python3 scripts/preprocess_models.py
One JSON per dataset; today only Liver_GSE14520_U133A has trained models.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "public" / "data" / "models"
DATASET = "Liver_GSE14520_U133A"
MODELS = [("FNN", "FNN/best_fnn_metrics.json"), ("KMeans", "KM/best_kmeans_metrics.json"),
          ("KNN", "KNN/best_knn_metrics.json"), ("Naive Bayes", "NB/best_nb_metrics.json"),
          ("Random Forest", "RF/best_rf_metrics.json"), ("SVM", "SVM/best_svm_metrics.json")]
# Evaluation protocol of each model, read from the train.py files.
PROTOCOL = {"SVM": "full-cohort", "KMeans": "unsupervised"}

metrics = {}
for name, f in MODELS:
    p = ROOT / "models" / f
    if not p.exists():
        raise SystemExit(f"missing metrics file: {p}")
    m = json.loads(p.read_text())
    m["protocol"] = PROTOCOL.get(name, "cv10")
    metrics[name] = m
OUT.mkdir(parents=True, exist_ok=True)
(OUT / f"{DATASET}.json").write_text(json.dumps(metrics, separators=(",", ":")))
print("wrote", OUT / f"{DATASET}.json")
