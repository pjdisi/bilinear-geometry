# Experiment notes

## Data and objectives

Each domain and topology has 300 training, 50 validation and 50 test graphs. Each graph has 20 descriptions, all assigned to the same split. The data seed is 0. The probe seeds are 0, 1 and 2. The [split settings and identifier lists](configs/data.json) retain the original vocabulary choices. Social uses the parent graphs and vocabulary in [social_properties.py](dualprobe/data/social_properties.py) and [typed_graphs.py](dualprobe/data/typed_graphs.py).

Graphs have two forward relations and two explicit converse channels. Entry `[r, i, j]` asserts that entity `i` bears relation `r` to entity `j`. Gold labels record stated directed facts and their formal converses. No additional closure is inferred for symmetric or transitive predicates. The probes are fitted separately for each domain, topology, backbone, block and rank.

- **Dual** projects each entity through a shared matrix, then applies independent source and target maps for each relation. Figure 2 shows the raw cosine. Training divides this cosine by the temperature of 0.1 before computing the one-hop binary loss and transition probabilities. The loss adds equally weighted destination cross-entropy and balanced one-hop binary cross-entropy. The latter includes absent edges. Row-softmax transition matrices compose in relation order.
- **Polar** uses Euclidean distances and learned relation directions. Its loss is the per-graph soft Spearman loss on the strict upper triangle plus five times angular mean squared error. For each forward relation, the code pairs `z_i − z_j` with `relation_dirs[r]`. In the paper's notation, `u_r = −relation_dirs[r]`, so the cosine with `z_j − z_i` is identical. All domains use undirected graph distances and the stated typed occurrences. Soft ranks use the CPU `torchsort` operator with L2 regularization of 0.001.
- **Bilinear** is the Social control. It scores pairs with an unnormalized learned relation matrix between the two shared projections. It composes latent relation matrices.

Training runs 6,000 AdamW updates with batches of 100 descriptions and weight decay 0.01. The stored rates remove the dependency on earlier validation runs and their checkpoints. Graph decoding selects one threshold per relation by validation balanced accuracy over nonself pairs. Polar first selects a distance cutoff for adjacency and then fits the relation thresholds with that cutoff fixed. Exact match requires every directed nonself relation decision to be correct. Edge F1 pools positive memberships.

For composition, training covers each relation repeated one to four times and both orders of each converse pair. A single validation threshold is selected on those 20 supervised sequences, giving equal weight to empty and nonempty answer sets. The held-out sets contain 8, 60 and 252 sequences at two, three and four hops. Thresholding occurs after the final product. Returns to the source entity count as valid answers.

## Model environments

The original jobs used different environments for extraction and fitting. The intermediate `.pt` cache lets those stages run separately. Use only locally obtained model files. The [backbone list](configs/experiments.json) records model IDs, the available checkpoint revisions and the reference blocks. The [model setup guide](MODELS.md) explains the file checks and optional Hub downloads. Llama records include metadata hashes and shard sizes. The exact Llama weight revisions are unknown.

- **Llama and OLMo.** The paper runtime used PyTorch 2.7.0, Transformers 4.53.0.dev0 and tokenizers 0.21.1. The requirements allow the 4.53 series. The exact development build may differ from the installed release. The OLMo loader checks the effective tokenizer rules. The 70B run used two H100s, balanced placement and batch size one. The random control initializes the 8B configuration at seed 0 in BF16 and computes in float32 with math attention.
- **Mamba-2.** Use PyTorch 2.8 with CUDA and the native `mamba_ssm` implementation from [state-spaces/mamba at the recorded revision](https://github.com/state-spaces/mamba/tree/e9594ce1c732d97440f0332fdc43170a2294dbfa). Install `sentencepiece` and `protobuf` for conversion. Follow the [conversion instructions](MODELS.md#optional-hub-download) once and pass `models/mamba-native` to `extract.py`. Block 21 is native index 20. The final block uses the final normalization.
- **xLSTM.** Use a separate CUDA environment with PyTorch 2.7.0, Transformers 4.57.3, tokenizers 0.22.1, xlstm 2.0.6, mlstm-kernels 2.0.6 and Triton 3.3.0. Set `DISABLE_LLVM_OPT=1` for extraction. The readout adds one BOS token and preserves the original texts. Some fact mentions split into multiple tokens. For Social the readout uses the last subtoken of each query name. In the four other domains the query identifiers are single tokens. The final block uses the output normalization. The loader checks for the external xLSTM blocks and the effective kernel settings in `configs/experiments.json`.

## Implementation provenance

The table identifies the original research files used to assemble this edition. The entry points and cache format were simplified for local paths. The original Slurm submission, monitoring and recovery scripts are omitted.

| Release component | Research source |
| --- | --- |
| Graph generation | The corresponding `dualprobe/` data modules, `run_five_entity_layerwise.py`, `run_five_entity_backbones.py` and `run_semantic_domain_campaign.py` |
| Model setup | `prepare_model.py` adapts `stage_social_scaling_assets.py` to a single model. The inventory combines original staging records, xLSTM manifests and the NVIDIA conversion hashes. |
| Entity extraction | `typed_features.py`, `benchmark_readout.py`, `scaling_backbones.py`, `xlstm_readout.py`, `audit_xlstm_tokenizer.py` and `convert_nvidia_mamba.py` |
| Probe definitions | `probability_paths.py`, `typed_composition.py`, `architectures.py`, `revision_polar.py` and `v2_objectives.py` |
| Objectives and optimization | `paper_decoding.py`, `absence_objective.py`, `revision_polar.py`, `run_paper_decoding.py`, `run_paper_revision.py` and `run_social_absence.py` |
| Decoding and composition | `five_entity_auxiliary.py` (Figure 2 example), `run_chain_size_control.py`, `social_paper_metrics.py`, `paper_decoding.py`, `revision_composition.py` and `exact_match_metrics.py` |
| Learning rates | Frozen reference settings for Llama and Mamba, per-checkpoint OLMo and control settings, xLSTM Social validation selections, and the original Social shared-raw selections for Bilinear |
| Saved scores | [Source names and SHA-256 digests](results/sources.json) for the numerical inputs to Figures 3–7 |
