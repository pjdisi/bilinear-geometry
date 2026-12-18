"""Train and evaluate probes on one set of frozen language model activations."""
import argparse
from itertools import product
import json
from pathlib import Path

import torch

from dualprobe.evaluation import calibrate, evaluate
from dualprobe.experiment import PROBES, SETTINGS, datasets, fingerprint, learning_rate
from dualprobe.training import fit


@torch.inference_mode()
def example(model, features, dataset):
    """Match the Figure 2 export batch and retain its first example."""
    # The original export projected the first descriptions of three distinct
    # graphs together. Preserve that batch shape and compute raw cosines directly.
    first = {}
    for index, row in enumerate(dataset.examples):
        first.setdefault(row["graph_id"], index)
        if len(first) == 3:
            break
    z = model.project(features[list(first.values())])
    query, key = model.normalized_roles_projected(z)
    cosine = (query @ key.transpose(-1, -2))[0]
    row = dataset.examples[0]
    return dict(graph_id=row["graph_id"], example_index=0, text=row["text"],
                names=[dataset.vocabulary[i] for i in row["entity_ids"]],
                relations=dataset.relation_names, gold=row["adjacency"].tolist(),
                cosine=cosine.cpu().tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True, help="File produced by extract.py")
    parser.add_argument("--probes", nargs="+", choices=PROBES, default=["dual", "polar"])
    parser.add_argument("--ranks", nargs="+", type=int, choices=SETTINGS["ranks"], default=[16])
    parser.add_argument("--seeds", nargs="+", type=int, choices=SETTINGS["seeds"], default=SETTINGS["seeds"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True, help="Directory for this group of fits")
    args = parser.parse_args()

    if not args.features.is_file():
        parser.error(f"Missing features: {args.features}. Create this file with extract.py first.")
    fits = list(product(args.probes, args.ranks, args.seeds))
    if len(set(fits)) != len(fits):
        parser.error("Use each probe, rank and seed only once.")
    # Check the whole request before the first fit. A late failure could cost
    # several full training runs and leave a partial output directory.
    for probe, rank, seed in fits:
        path = args.output / f"{probe}-r{rank}-s{seed}"
        if path.exists():
            parser.error(f"{path} exists. Select only missing fits or choose a new --output.")
    if "polar" in args.probes:
        try:
            import torchsort
            if not callable(getattr(torchsort, "soft_rank", None)):
                parser.error("Polar requires a torchsort installation with soft_rank.")
        except (ImportError, OSError) as exc:
            parser.error(f"Polar requires torchsort built for your PyTorch installation ({exc}). "
                         "See requirements.txt or use --probes dual for a Dual-only run.")

    cache = torch.load(args.features, map_location="cpu", weights_only=True)
    spec = cache["spec"]
    splits = datasets(spec)
    if cache["hashes"] != {key: fingerprint(data) for key, data in splits.items()}:
        raise ValueError("Cached features and reconstructed datasets differ")
    if "bilinear" in args.probes and (spec["domain"] != "social" or spec["entities"] != 5
                                     or spec["model"] not in ("llama", "mamba2_8b")):
        parser.error("Bilinear is the five-entity Social control for Llama 8B and Mamba")
    features = {key: x.to(device=args.device, dtype=torch.float32)
                for key, x in cache["features"].items()}
    training = {key: SETTINGS[key] for key in ("steps", "batch_size", "temperature", "weight_decay")}
    for probe, rank, seed in fits:
        kind = PROBES[probe]
        lr = learning_rate(spec["model"], spec["topology"], kind)
        path = args.output / f"{probe}-r{rank}-s{seed}"
        path.mkdir(parents=True, exist_ok=False)
        print(f"Fitting {path.name} with learning rate {lr}", flush=True)
        model = fit(features["train"], splits["train"], kind, rank=rank, seed=seed, lr=lr, **training)
        calibration = calibrate(model, features["validation"], splits["validation"], kind)
        metrics = {name: evaluate(model, features[name], data, kind, calibration)
                   for name, data in splits.items() if name not in ("train", "validation")}
        result = dict(**spec, probe=probe, rank=rank, seed=seed, lr=lr, **training,
                      parameters=sum(p.numel() for p in model.parameters()),
                      data_hashes=cache["hashes"], calibration=calibration, metrics=metrics)
        if probe == "dual":
            result["example"] = example(model, features["test"], splits["test"])
        (path / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        torch.save(model.cpu().state_dict(), path / "probe.pt")
        print(f"{path.name}  test exact match {metrics['test']['typed_graph_exact']:.2%}", flush=True)


if __name__ == "__main__":
    main()
