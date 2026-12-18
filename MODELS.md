# Model setup and cluster handoff

The paper uses frozen language models. [extract.py](extract.py) loads one model
from disk and saves the entity vectors for one completed block. [train.py](train.py)
fits the probes from those vectors and never loads the language model. The
[saved scores](results/README.md) can be read without either stage.

## What comes from where

| Component | In this repository | Supplied separately |
| --- | --- | --- |
| Models | [Model IDs and settings](configs/experiments.json), [file records](configs/model_files.csv), [setup helper](prepare_model.py), readout code | Model classes from installed libraries, checkpoint files and fast tokenizers |
| Data | Graph generation, prompts, entity spans, splits and shifts | No external dataset is needed |
| Probes | Dual, Polar and Bilinear classes, training, calibration and evaluation | PyTorch, NumPy and compiled `torchsort` for Polar |
| Outputs | Seed scores for Figures 3–7 and the aggregation script | Generate activation caches, fitted probes and fresh scores with the two entry points |
| Cluster | Runtime notes, storage estimates and a first comparison in [AGENTS.md](AGENTS.md) | Access permissions, an environment for each stage, storage paths, Slurm scripts, job recovery and aggregation of new runs |

## Model classes and checkpoints

[features.py](dualprobe/backbones/features.py) and [xlstm.py](dualprobe/backbones/xlstm.py)
contain the project-specific loading, token alignment, layer selection and entity
readout. The installed libraries provide the underlying network implementations.
The loaders use a fast `AutoTokenizer` and select the final mention of each entity
in the relationship question.

| Model key and Hub source | Code path | Files to prepare |
| --- | --- | --- |
| [`llama`](https://huggingface.co/meta-llama/Llama-3.1-8B) and [`llama70b`](https://huggingface.co/meta-llama/Llama-3.1-70B) | Transformers `AutoConfig` and `AutoModel.from_pretrained` | Llama 3.1 base checkpoints, 8B or 70B. The 70B readout uses one process across two GPUs. |
| `llama8b_random` | Transformers `AutoModel.from_config`, initialization seed 0 | Llama 8B config and tokenizer only. The control initializes its own weights. |
| [`olmo2_*`](https://huggingface.co/allenai/OLMo-2-1124-7B) | Transformers `AutoModel.from_pretrained` | Six distinct 7B snapshots. The suffix denotes billions of training tokens. For example, `olmo2_210b` is the 210B-token checkpoint. |
| [`mamba2_8b`](https://huggingface.co/nvidia/mamba2-8b-3t-4k) | Native `MambaLMHeadModel` from `mamba_ssm.models.mixer_seq_simple` | Original NVIDIA checkpoint and SentencePiece model. [Convert once](dualprobe/backbones/convert_mamba.py) before extraction. |
| [`xlstm`](https://huggingface.co/NX-AI/xLSTM-7b) | Transformers `AutoModel` with external `xlstm` blocks and `mlstm-kernels` | Pinned xLSTM-7B snapshot. Use the separate runtime and set `DISABLE_LLVM_OPT=1`. |

See [EXPERIMENTS.md](EXPERIMENTS.md#model-environments) for the package versions.
The main requirements file covers probe fitting and Llama/OLMo extraction.
Mamba-2 also uses Transformers for the tokenizer. Keep the xLSTM environment
separate because its Transformers version differs.

## Prepare one model

Run from the repository root with Python 3.11 or 3.12. To see the required
files without a GPU or a network connection, run `python3 prepare_model.py --model llama`.

**If you already have Llama 3.1 8B**, replace the example path below with
your local checkpoint directory. The offline check prints the absolute path
on success. This command stores it in `MODEL_DIR` for the [first comparison](README.md#run-one-comparison).

```sh
MODEL_DIR="$(python3 prepare_model.py --model llama --check models/Llama-3.1-8B)"
```

**If you need to download the model**, use the Llama command below instead.
If staging and extraction run in different jobs, pass the saved path as
`MODEL_DIR` in the extraction job.

If the tokenizer is stored separately, pass the same `--tokenizer-path DIR` to
the check and extraction. A check reads each file with a recorded SHA-256 digest.
Do it once per snapshot on a suitable staging host. Reading all the shards can
be expensive on a shared filesystem.

### Optional Hub download

Only use `--download` on a host allowed to contact the Hub. This option needs
[`huggingface_hub`](https://huggingface.co/docs/huggingface_hub/en/guides/download).
Install it in the staging environment with `python3 -m pip install huggingface_hub` if needed.
For [gated models](https://huggingface.co/docs/hub/models-gated), obtain access
and authenticate through your account before staging. Keep credentials outside
the repository. Choose a cache on storage visible to the compute job.

```sh
python3 prepare_model.py --model olmo2_210b --download models/hub
```

The helper requests only the files for that model key, checks them, and prints
the snapshot directory. For Transformers checkpoints, pass the directory to
`extract.py --model-path`. Mamba-2 needs the conversion below first.
Keep the Hub cache intact because snapshots can link to files elsewhere in it.

**Llama.** The archived runs used existing shared checkpoints. Their Hub commit
IDs were not recorded. For a download, set `LLAMA_REVISION` to the full 40-character
commit from the chosen base model's Hub history. Record this choice with the run.

```sh
MODEL_DIR="$(python3 prepare_model.py --model llama \
  --revision "${LLAMA_REVISION:?}" --download models/hub)"
```

The original records cover the Llama configuration, tokenizer and index hashes
and the sizes of the pretrained weight shards. Those checks cannot establish
identical weight contents. OLMo, xLSTM and Mamba-2 have pinned revisions and
SHA-256 digests for every requested file. Investigate any mismatch before reuse.

**Mamba-2.** Check or download the original NVIDIA files. Set `MAMBA_SOURCE`
to the printed directory and run the conversion in the Mamba environment.

```sh
python3 -m dualprobe.backbones.convert_mamba \
  --checkpoint "$MAMBA_SOURCE/release/mp_rank_00/model_optim_rng.pt" \
  --tokenizer "$MAMBA_SOURCE/mt_nlg_plus_multilingual_ja_zh_the_stack_frac_015_256k.model" \
  --output models/mamba-native
```

Pass `models/mamba-native` to extraction. Retain the conversion record.

## Run on the cluster

The [README comparison](README.md#run-one-comparison) uses the same settings.
In a scheduled GPU allocation, set `MODEL_DIR` to the checked Llama 8B
snapshot and `RUN_DIR` to a fresh writable directory on cluster storage.
Use the appropriate environment for each stage. No Hub connection is needed
during extraction or fitting.

```sh
set -eu
export HF_HUB_OFFLINE=1
python3 extract.py --model llama --model-path "${MODEL_DIR:?}" \
  --domain social --topology cycles --block 12 --output "${RUN_DIR:?}/features.pt"
python3 train.py --features "$RUN_DIR/features.pt" --probes dual polar \
  --ranks 16 --seeds 0 --output "$RUN_DIR/fits"
```

This first comparison uses one extraction and two full fits. Use separate jobs
if the stages need different environments. In that case, start fitting after
extraction succeeds. See [AGENTS.md](AGENTS.md#start-here-for-cluster-work)
for expected files, parameter counts and scores. The preparation helper and
these commands do not submit jobs.
