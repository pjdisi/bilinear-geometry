"""Settings and data shared by feature extraction and probe fitting."""
import csv
import hashlib
import json
from pathlib import Path

from .data import datasets_for, prompt_for, social_splits

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SETTINGS = json.loads((CONFIGS / "experiments.json").read_text())
BACKBONES = SETTINGS["backbones"]
PROBES = {"dual": "qk_cosine", "polar": "polar", "bilinear": "shared_raw"}


def learning_rate(model, topology, kind):
    """Read the fixed selection for this backbone, topology and probe."""
    with (CONFIGS / "learning_rates.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if (row["model"], row["topology"]) == (model, topology) and row[kind]:
                return float(row[kind])
    raise ValueError(f"No paper setting for {model}/{topology}/{kind}")


def datasets(spec):
    if spec["entities"] == 5:
        return datasets_for(spec["domain"], spec["topology"], shifts=spec["shifts"])
    if spec["domain"] != "social" or spec["topology"] != "chains" or spec["shifts"]:
        raise ValueError("The size control uses ordinary Social chains")
    return social_splits("chains", n_entities=spec["entities"])


def fingerprint(dataset):
    """Bind the saved feature rows to the same prompts, positions and gold graph."""
    digest = hashlib.sha256()
    for row in dataset.examples:
        prompt, ids, spans = prompt_for(dataset, row)
        record = [row["graph_id"], prompt, ids, spans, row["adjacency"].tolist()]
        digest.update(json.dumps(record, separators=(",", ":")).encode())
    return digest.hexdigest()
