# Working on bilinear-geometry

This is the standalone code for *Bilinear Geometry Represents Semantic Structures in Neural Networks*.
Keep it usable from a clean checkout without the authors' research workspace.
Read [README.md](README.md) for the figure map and [EXPERIMENTS.md](EXPERIMENTS.md)
for the data, model runtimes and probe objectives. [MODELS.md](MODELS.md)
maps the external model classes to the local loaders and shows the commands
for staging a snapshot and running the first comparison.

## Start here for cluster work

`extract.py` saves one completed block for one model, domain and topology.
`train.py` reuses that file across probes, ranks and seeds. The standalone
pipeline has not yet been verified end to end on a cluster. `prepare_model.py`
can plan, check or fetch a snapshot. Site-specific environment setup, job
submission, recovery and aggregation of new fits remain to be implemented.

The first task is to prepare a dry run of the README's Social cycles example.
Both `extract.py` and `train.py` execute real work when invoked. Keep them
usable on their own and put scheduler wrappers under `cluster/` as needed.
Keep accounts, private paths and secrets out of Git.

1. Run `python3 prepare_model.py --model llama` for an offline list of files.
   Use `--check DIR` on an existing snapshot before considering a download.
   Add a site-specific plan for paths, runtimes, commands, resources and
   outputs. Flag missing inputs without loading the model or submitting jobs.
2. When execution is in scope, start with one scheduled extraction for
   `llama`, Social cycles, five entities, block 12, ordinary splits. Fit
   `--probes dual polar --ranks 16 --seeds 0` from that single cache.
   This runs two full 6,000-update fits. There is no short-run CLI flag.
3. Expect finite FP32 tensors shaped `[6000, 5, 4096]`, `[1000, 5, 4096]`
   and `[1000, 5, 4096]` for train, validation and test. Check both fit
   directories for a readable `probe.pt` and `results.json`, matching
   dataset hashes, validation calibration and 50 test graphs each.
   Check the fit metadata against the following two rows.

   | Fit directory | Learning rate | Trainable parameters |
   | --- | ---: | ---: |
   | `dual-r16-s0` | 0.0001 | 67,584 |
   | `polar-r16-s0` | 0.001 | 65,568 |

   The original Figure 2 cycles example has Anna, Betty, Blake, Caleb and
   David in that order. Check `example.names` and `example.graph_id` in the
   Dual result against those names and the first test graph ID
   `86ed8398237198ebfc8e3dfa0ded5b3eea905bc6e5aaff111b6b722430815446`.

4. Compare `100 * metrics.test.typed_graph_exact` with the corresponding
   `seed0` rows in `results/scores.csv` for Figure 3, `llama`, x=12,
   `social`, `cycles`. The saved scores are 88.8% for Dual and 0% for
   Polar. A zero score alone does not mean a job failed. Report differences
   along with the runtime details. Check the data, model revision, readout
   block, training settings and calibration before interpreting deviations.

The figures share fits. Use the [figure map](README.md#experiments) to
plan reuse. Figure 7 already lives under `metrics.test.composition` in the
Dual results for Figure 3. The rank-16 results at the reference blocks also
contribute to Figure 6. Keep these fits when extending an existing run.

## Stage models once

Use `configs/experiments.json` for model IDs and `configs/model_files.csv` for
file checks. Resolve model IDs to local directories via site configuration. Pass `--model-path` and, when needed,
`--tokenizer-path`. Check shared storage for matching assets first. Stage
missing authorized assets once through the site's approved route. The optional
`--download CACHE` mode contacts the Hub and can transfer large files. Keep
compute jobs offline and credentials out of scripts, logs and manifests.

| Component | What the cluster setup must preserve |
| --- | --- |
| Probe fitting | Install a compatible PyTorch build before compiling `torchsort`. Polar uses its CPU soft ranks even during GPU fitting. |
| Llama 8B | Record the actual weights revision or digest. The recorded config hash alone cannot identify the weights. Keep the seed-0 random control separate. |
| Llama 70B | Use one process with two visible GPUs for balanced placement and batch size one. The paper used two H100s. |
| OLMo | Check all six local snapshots against the revisions in `configs/experiments.json`. They share configuration and tokenizer files, so the tokenizer check alone cannot distinguish the weights. Keep the loaded tokenizer check in `dualprobe/backbones/features.py`. |
| Mamba-2 | Use the native CUDA stack in `EXPERIMENTS.md`. Convert the pinned NVIDIA files once with `dualprobe.backbones.convert_mamba`. Retain the hash checks and `conversion.json`. |
| xLSTM | Use the separate Transformers 4.57.3 environment, set `DISABLE_LLVM_OPT=1` before launch and preserve the explicit BOS and configured kernels. |

`requirements.txt` covers fitting and Llama/OLMo extraction. Follow the
separate runtime notes for the other backbones. Record actual package,
CUDA and driver versions per stage. Build environments outside array jobs.

## Plan Slurm jobs and storage

- Confirm the target site, allocation, GPU type, time limit and byte/inode
  quotas. Keep site settings configurable. Only submit work within the
  user's requested scope. Use the scheduler for model loads and compute.
- On Jean Zay, check current site rules and the active project. Never SSH to
  compute nodes. Check `$DSDIR` for shared models. Use `$SCRATCH` for disposable
  caches and retain manifests and results in persistent project storage.
  Request host RAM via CPU allocation and omit Slurm memory flags.
- Freeze source and config hashes with each run. Give each array index
  an explicit task record. Log job and task IDs, arguments, environment,
  resources, paths and outcomes. Measure host RAM, GPU memory, elapsed time,
  disk and inodes separately before choosing concurrency.
- Give each cache one writer. Record weights, tokenizer, runtime, extraction
  code, block, domain, topology, entity count, shifts and feature checksum.
  Dataset fingerprints identify the inputs and labels. They cannot verify
  which weights produced the vectors. Reuse matching features across fits.
  Include `--shifts` up front when needed. The CLI evaluates shifts after
  fitting in the same invocation. It has no separate command to reload a
  finished probe.
- Budget about 625 MiB per ordinary five-entity, width-4096 block. Retaining
  all 35 domain/topology pairs across 32 Llama and 56 Mamba blocks would
  take about 1.84 TiB for features alone. Before a layer sweep, consider
  streaming selected entity vectors for multiple blocks per forward.
  Compare against the single-block path, including the final normalization.

## Handle interruptions

Use unique attempt paths. `extract.py` writes directly to a new file.
`train.py` requires new fit directories and writes JSON before the weights.
Neither resumes partial writes. Verify all expected artifacts before
publishing a completion record with an atomic rename. Reconcile saved job
IDs with `squeue`, `sacct` and the outputs before resubmitting. Preserve
successful fits and retry only missing or failed combinations. The three
training lists form a Cartesian product, so sparse retries may need
separate commands.

## Reproducibility

When reproducing the paper, use the original graph splits, prompts, query
positions, block numbering and objectives. Read the original learning rates
from `configs/learning_rates.csv`.
Fit on the training split and choose thresholds on validation. Reuse the
same probe and thresholds for test, new names and paraphrases.

For paper comparisons, average categories within each of the three seeds
before computing variation across seeds. See [results/README.md](results/README.md)
for each figure's calculation. `results/replay.py` reads the saved paper scores.
Keep those files intact and save new runs separately. Check for missing or
duplicate fits before aggregating.

For new experiments, record what changed so others can compare the runs.

## Handoff

Summarize what you prepared, submitted, completed and verified. Include the
source revision, job IDs, artifact locations, unresolved failures and next
step. Keep weights, features and full logs out of Git.
