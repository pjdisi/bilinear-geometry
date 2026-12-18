"""Recompute the aggregate statistics behind Figures 3–7 from saved scores."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
REFERENCE = {"llama": 12, "mamba2_8b": 21}


def aggregate():
    path = ROOT / "scores.csv"
    manifest = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["scores_sha256"]:
        raise ValueError("scores.csv differs from the frozen input")

    # All panels are balanced. A row is one domain × topology, except for
    # Figs 5–6 (already averaged over topologies) and Fig 7 (one row per hop).
    groups = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            fig = int(row["figure"])
            key = fig, row["model"], row["probe"], row["x"]
            scores = tuple(float(row[f"seed{i}"]) for i in range(3))
            groups[key + ("overall", "all", row["parameters"])].append(scores)
            if fig in (3, 4):
                for view in ("domain", "topology"):
                    groups[key + (view, row[view], "")].append(scores)

    points = {}
    for key, scores in groups.items():
        fig, model, probe, x, view, category, parameters = key
        expected = {"domain": 7, "topology": 5,
                    "overall": {3: 35, 4: 35, 5: 5, 6: 5, 7: 105}[fig]}[view]
        if len(scores) != expected:
            raise ValueError(f"Incomplete group {key}")
        # Average categories within each seed before calculating uncertainty.
        seeds = [mean(column) for column in zip(*scores)]
        points[key[:-1]] = dict(figure=fig, model=model, probe=probe, x=x, view=view,
                               category=category, parameters=parameters,
                               seed0=seeds[0], seed1=seeds[1], seed2=seeds[2],
                               mean=mean(seeds), sample_sd=stdev(seeds),
                               minimum=min(seeds), maximum=max(seeds))
    return points


def report(points):
    def score(fig, model, x, probe="Dual", topology=None):
        view = "topology" if topology else "overall"
        return points[fig, model, probe, str(x), view, topology or "all"]["mean"]

    print("Graph exact match (%)   |   Means across three optimization seeds")
    for model, block in REFERENCE.items():
        for topology in ("chains", "cycles", "noncommuting"):
            dual, polar = [score(3, model, block, p, topology) for p in ("Dual", "Polar")]
            print(f"Fig 3   {model:10}  block {block}  {topology:13}  Dual {dual:5.1f}   Polar {polar:5.1f}")
    for tokens in (5, 42, 210, 839, 1678, 3896):
        print(f"Fig 4   OLMo-2 7B   {tokens:4}B tokens   Dual {score(4, 'olmo2_7b', tokens):5.1f}")
    for model in ("llama", "mamba2_8b", "llama70b", "llama8b_random"):
        splits = ("test",) if model == "llama8b_random" else ("test", "names", "paraphrase")
        values = "   ".join(f"{split} {score(5, model, split):.1f}" for split in splits)
        print(f"Fig 5   {model:15} Dual   {values}")
    for model, block in REFERENCE.items():
        value = score(6, model, 16)
        # Three different source files report the same reference fits.
        for fig, x in [(3, block), (5, "test")]:
            if abs(score(fig, model, x) - value) > 1e-10:
                raise ValueError(f"Reference scores disagree for {model}")
        print(f"Fig 6   {model:10}  block {block}  rank 16   Dual {value:.1f}")
    print("\nAnswer-set exact match (%)   |   Equal mean over 2, 3 and 4 hops")
    for model in REFERENCE:
        curve = [p for p in points.values() if p["figure"] == 7 and p["model"] == model]
        peak = max(curve, key=lambda p: p["mean"])
        print(f"Fig 7   {model:10}  observed peak {peak['mean']:.2f} at block {peak['x']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Write all points to a new CSV file")
    args = parser.parse_args()
    if args.csv and args.csv.exists():
        parser.error(f"{args.csv} exists. Choose a new --csv filename or omit --csv for the report.")
    points = aggregate()
    report(points)
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=next(iter(points.values())).keys())
            writer.writeheader()
            writer.writerows(points.values())
        print(f"\nWrote {len(points):,} rows to {args.csv}")


if __name__ == "__main__":
    main()
