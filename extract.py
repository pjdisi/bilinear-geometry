"""Extract a completed block once, then reuse it for different probe fits."""
import argparse
from pathlib import Path

import torch

from dualprobe.data import DOMAINS, TOPOLOGIES
from dualprobe.experiment import BACKBONES, datasets, fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=BACKBONES, required=True)
    parser.add_argument("--model-path", type=Path, required=True, help="Local model directory")
    parser.add_argument("--tokenizer-path", type=Path, help="Defaults to the model directory")
    parser.add_argument("--domain", choices=DOMAINS, required=True)
    parser.add_argument("--topology", choices=TOPOLOGIES, required=True)
    parser.add_argument("--block", type=int, help="One-based completed block, defaults to reference")
    parser.add_argument("--entities", type=int, choices=[4, 5, 6], default=5)
    parser.add_argument("--shifts", action="store_true", help="Include new names and new wording")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True, help="New .pt file")
    args = parser.parse_args()
    backbone = BACKBONES[args.model]
    block = args.block if args.block is not None else backbone["reference_block"]
    if block != backbone["reference_block"] and not 1 <= block <= backbone.get("blocks", 0):
        parser.error("Choose a completed block from the paper's supported range")
    if args.shifts and args.model not in ("llama", "mamba2_8b", "llama70b"):
        parser.error("Shifted evaluations use pretrained Llama or Mamba")
    if args.entities != 5 and (args.model not in ("llama", "mamba2_8b") or args.domain != "social"
                              or args.topology != "chains" or args.shifts):
        parser.error("The size control uses ordinary Social chains with Llama 8B or Mamba.")
    if args.output.exists():
        parser.error(f"{args.output} exists. Reuse it with train.py or choose a new --output.")
    if not args.model_path.is_dir():
        parser.error(f"Missing model directory: {args.model_path}. See MODELS.md for setup.")
    if args.tokenizer_path and not args.tokenizer_path.is_dir():
        parser.error(f"Missing tokenizer directory: {args.tokenizer_path}")
    # Hub snapshots carry the commit in their path. OLMo checkpoints share
    # architecture and tokenizer metadata, so those checks cannot identify one.
    snapshot = args.model_path.resolve()
    if (args.model.startswith("olmo2_") and snapshot.parent.name == "snapshots"
            and len(snapshot.name) == 40 and snapshot.name != backbone["revision"]):
        parser.error(f"{args.model} requires snapshot {backbone['revision']}, got {snapshot.name}.")
    spec = dict(model=args.model, domain=args.domain, topology=args.topology,
                block=block, entities=args.entities, shifts=args.shifts)
    splits = datasets(spec)
    if args.model == "xlstm":
        from dualprobe.backbones.xlstm import extract_xlstm
        features = extract_xlstm(splits, args.model_path, block, args.tokenizer_path,
                                 args.device, backbone["kernel_settings"])
    else:
        from dualprobe.backbones.features import extract
        features = extract(splits, args.model_path, block, backbone=args.model,
                           tokenizer_path=args.tokenizer_path, device=args.device,
                           batch_size=1 if args.model == "llama70b" else 4)
    hashes = {name: fingerprint(data) for name, data in splits.items()}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as file:
        torch.save(dict(spec=spec, hashes=hashes, features=features), file)
    print(f"Saved block {block} to {args.output}")


if __name__ == "__main__":
    main()
