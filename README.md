# Bilinear Geometry Represents Semantic Structures in Neural Networks

Can a probe recover **who is related to whom** from the hidden states of a language model? This repository contains the graph generators, frozen model readouts, probe objectives and evaluation code for the paper.

## Start with the results

Unzip the archive and open a terminal in the `bilinear-geometry` folder, alongside this README. All commands below run from that folder. With Python 3.11 or 3.12 you can read the saved results offline, with no package installation, GPU or model access.

```sh
python3 results/replay.py
```

The report summarizes Figures 3–7. For example, the Figure 6 rank-16 Dual scores should be **85.5% for Llama** and **84.6% for Mamba**. To export all 2,580 rows, run `python3 results/replay.py --csv points.csv` with a new filename. The [results guide](results/README.md) explains the averages, units and uncertainty.

## Models and infrastructure

The repository includes the [model setup helper](prepare_model.py), [checkpoint inventory](configs/experiments.json) and [entity readout code](dualprobe/backbones/features.py). The language model classes come from Transformers, native `mamba_ssm` and external `xlstm`. The probe classes are implemented here. Model weights, tokenizer files, activation caches and trained probe checkpoints are separate. Cluster paths and Slurm submission scripts are site-specific.

See [Model setup and cluster handoff](MODELS.md) to check existing assets offline, optionally download a single Hugging Face snapshot, or prepare the first GPU job. Preview the files for a model without downloading anything.

```sh
python3 prepare_model.py --model llama
```

## Where to read the method

| Question | Code |
| --- | --- |
| Which facts, graph structures and questions did the models see? | [Datasets](dualprobe/data/datasets.py) and [relation templates](dualprobe/data/semantic_domain_catalogue.py) |
| Which hidden states represent entities? | [Backbone readout](dualprobe/backbones/features.py) and [xLSTM](dualprobe/backbones/xlstm.py) |
| How are the probe scores computed? | [Dual, Polar and Bilinear](dualprobe/probes.py) |
| What do the probes learn? | [Losses](dualprobe/objectives.py), [path products](dualprobe/paths.py) and [training loop](dualprobe/training.py) |
| How are thresholds and metrics computed? | [Graph decoding](dualprobe/evaluation.py) and [composition](dualprobe/composition.py) |

To see a complete example without downloading a language model, install PyTorch and run the following from the repository root.

```python
from dualprobe.data import datasets_for, prompt_for

data = datasets_for("social", "cycles")["train"]
row = data.examples[0]
question, ids, spans = prompt_for(data, row)
print(question)
print([data.vocabulary[i] for i in ids])
print(data.relation_names, row["adjacency"].int())
```

## Run one comparison

The original experiments ran as separate cluster jobs. This standalone version exposes extraction and fitting as two commands. The full GPU workflow has not yet been verified end to end in this package.

Start with Social cycles, Llama 3.1 8B, block 12, rank 16 and seed 0. In a Python 3.11 environment, install a PyTorch build for your GPU first, then run `python3 -m pip install -r requirements.txt`. Polar needs the compiled `torchsort` package.

Follow [model setup](MODELS.md#prepare-one-model) to set `MODEL_DIR` to a checked snapshot. Run the following in a GPU allocation with a fresh output directory. This comparison fits each probe for 6,000 updates.

```sh
RUN_DIR=runs/cycles
python3 extract.py --model llama --model-path "${MODEL_DIR:?Set MODEL_DIR to the checked snapshot}" \
  --domain social --topology cycles --block 12 --output "$RUN_DIR/features.pt"

python3 train.py --features "$RUN_DIR/features.pt" --probes dual polar \
  --ranks 16 --seeds 0 --output "$RUN_DIR/fits"
```

Extraction saves one vector per entity at the final relationship question. Both probes reuse the cache. Each fit writes `probe.pt` and `results.json`. Look for `metrics.test.typed_graph_exact` in the following files. These are the archived seed-0 reference values for **Social cycles only**.

| Output under `runs/cycles/fits/` | Proportion | Percentage |
| --- | ---: | ---: |
| `dual-r16-s0/results.json` | 0.888 | 88.8% |
| `polar-r16-s0/results.json` | 0.000 | 0.0% |

To complete the three-seed comparison, reuse the cache and request only the remaining seeds. Existing fit directories are preserved.

```sh
python3 train.py --features "${RUN_DIR:?}/features.pt" --probes dual polar \
  --ranks 16 --seeds 1 2 --output "$RUN_DIR/fits"
```

Figure 3B averages each topology across Social, Family, Math, Spatial and Transport. Use a separate run directory per domain. The [saved results script](results/replay.py) always reads the archived scores. Fresh measurements stay in the fit directories.

## Experiments

Use the [model and block settings](configs/experiments.json) and the [learning rates](configs/learning_rates.csv) chosen in the original experiments. Each row gives the rates for one backbone and topology. The same selection applies across domains, optimization seeds, layers and ranks.

Unless a row specifies a subset, use all five domains, all seven topologies, five entities, Dual and Polar at rank 16, and seeds 0, 1 and 2. Block numbers count completed blocks starting at 1. The fixed reference blocks are 12 for Llama 8B and 21 for Mamba-2 8B.

| Final figure | Configuration |
| --- | --- |
| 2 | Social, Llama 8B block 12, Dual, seed 0. Use the first test example for each topology. The gold graph and raw cosines are in `results.json` under `example`. |
| 3 | Use completed blocks 1–32 for `llama` and 1–56 for `mamba2_8b`. |
| 4 | Six `olmo2_*` checkpoints at block 12. Supply the corresponding local revision for each checkpoint. |
| 5 | Extract with `--shifts` for `llama` (12), `llama70b` (30) and `mamba2_8b` (21). Reuse the fitted probe and validation thresholds on new names and wording. Run `llama8b_random` at block 12 with the 8B config and tokenizer, without shifts. |
| 6 | Use `--ranks 2 4 8 16 64 128 256` at the Llama 8B and Mamba reference blocks. Parameter counts come from the fitted probes. |
| 7 | Reuse the Dual fits from Figure 3. Average exact answer-set recovery equally over 2, 3 and 4 hops on held-out mixed sequences with nonempty targets. |
| 8 | `xlstm`, blocks 1–32, both probes, rank 16. |
| 9 | Use `--domain social --topology chains` at the Llama 8B and Mamba reference blocks. Extract a separate cache for each of `--entities 4`, `--entities 5` and `--entities 6`. |
| 12 | Social only, all seven topologies. Use the same models, blocks and seven ranks as Figure 6 with `--probes dual polar bilinear`. |

**Reading Figure 2.** The export keeps all four relation channels in source-by-target order. For each nonself pair, the paper displays the larger raw cosine from the first two channels, likes and trusts. The winning relation sets the hue. Positive intensity follows the square root of the cosine and negative values share one neutral color. No threshold or softmax is applied.

**Choosing blocks.** The paper uses the phrase “best layer” in parts of the results. The archived runs behind Figures 4–6 used the fixed blocks above. The reported rank-16 means of 85.5% and 84.6% come from blocks 12 and 21 respectively. Maximizing over the Figure 3 curves gives a different comparison.

Figure 1 is conceptual. Figures 10 and 11 use an earlier six-entity protocol with a different Polar objective and sequence evaluation. The current training commands cover the main protocol and the controls listed above. The release omits historical runners and figure layout code.

See [Experiment notes](EXPERIMENTS.md) for model environments, input conventions and implementation sources. [AGENTS.md](AGENTS.md) describes the first cluster run and which infrastructure remains to be built.
