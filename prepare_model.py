"""Plan, check or fetch one paper backbone. The default only prints a plan."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys


CONFIG = Path(__file__).resolve().parent / "configs"
TOKENIZER_FILES = {"tokenizer.json", "special_tokens_map.json", "tokenizer_config.json",
                   "merges.txt", "vocab.json"}


def check(directory, files, tokenizer=None):
    """Compare local assets with the measurements retained from the paper runs."""
    for row in files:
        name = row["file"]
        base = tokenizer if tokenizer and name in TOKENIZER_FILES else directory
        path = base / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing model asset: {path}")
        if row["bytes"] and path.stat().st_size != int(row["bytes"]):
            raise ValueError(f"File size differs from the paper record: {path}")
        if row["sha256"]:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != row["sha256"]:
                raise ValueError(f"SHA-256 differs from the paper record: {path}")


def download(repo, revision, cache_dir, files):
    from huggingface_hub import snapshot_download

    # Check small files before transferring the weight shards. This matters
    # for Llama, whose original Hub commit was not recorded.
    metadata, weights = [], []
    for row in files:
        if row["file"].endswith((".safetensors", ".pt")):
            weights.append(row)
        else:
            metadata.append(row)

    def fetch(group):
        directory = Path(snapshot_download(
            repo_id=repo, revision=revision, cache_dir=str(cache_dir),
            allow_patterns=[row["file"] for row in group], max_workers=2))
        check(directory, group)
        return directory

    directory = fetch(metadata)
    if weights:
        directory = fetch(weights)
    return directory


def main():
    models = json.loads((CONFIG / "experiments.json").read_text())["backbones"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=models, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", type=Path, metavar="DIR", help="Check a local snapshot offline")
    mode.add_argument("--download", type=Path, metavar="CACHE", help="Fetch into a Hub cache, then check")
    parser.add_argument("--tokenizer-path", type=Path, help="Separate tokenizer directory for --check")
    parser.add_argument("--revision", help="Full 40-character Hub commit for a Llama download")
    args = parser.parse_args()
    spec = models[args.model]
    if args.tokenizer_path and (not args.check or args.model == "mamba2_8b"):
        parser.error("--tokenizer-path applies to --check of a Transformers snapshot")
    if args.revision and ("revision" in spec or args.check):
        parser.error("--revision is only for planning or downloading a Llama snapshot")
    revision = spec.get("revision") or args.revision
    if (args.download or revision) and not re.fullmatch("[0-9a-f]{40}", revision or ""):
        parser.error("Supply --revision with the full Hub commit for this Llama snapshot")
    with (CONFIG / "model_files.csv").open(newline="") as stream:
        files = [row for row in csv.DictReader(stream) if row["model"] == args.model]
    if not files:
        parser.error("No recorded files for this model")

    if not (args.check or args.download):
        print(json.dumps(dict(model=args.model, repo=spec["repo"], revision=revision,
                              reference_block=spec["reference_block"], files=files), indent=2))
        return
    try:
        if args.download:
            directory = download(spec["repo"], revision, args.download, files)
        else:
            directory = args.check
            check(directory, files, args.tokenizer_path)
    except ImportError as exc:
        parser.error(f"Downloads require huggingface_hub ({exc}). See MODELS.md for setup.")
    except (OSError, ValueError) as exc:
        parser.error(f"{exc}. Check the model key, snapshot and tokenizer paths in MODELS.md.")
    size_only = sum(not row["sha256"] for row in files)
    print(f"Checked {len(files)} files ({size_only} by size only).", file=sys.stderr)
    print(directory.resolve())


if __name__ == "__main__":
    main()
