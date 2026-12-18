# Bilinear Geometry Represents Semantic Structures in Neural Networks

## Numerical checks for Figures 3–7

Run these commands from the `bilinear-geometry` repository root with Python 3.11 or 3.12. The script uses only the standard library and runs offline.

```sh
python3 results/replay.py
```

To save the data behind each curve and bar, choose a new output file.

```sh
python3 results/replay.py --csv points.csv
```

The script starts from saved scores. It computes the means and variation across seeds. For fresh extraction and training, use the two scripts at the repository root. The saved scores are independent of any new fits.

## Reading the results

Figures 3–6 report the percentage of descriptions for which every directed, typed, nonself edge decision is correct. Figure 7 reports the percentage of exact answer sets for nonempty targets. Dual is the cosine Q/K probe and Polar is the baseline.

| Figure | Meaning of x | Input for each seed | How to read the output |
| --- | --- | --- | --- |
| 3 | Completed model block | Exact match for each domain and topology at rank 16 | Panel A averages over seven topologies, panel B over five domains. The reference blocks are 12 for Llama 3.1 8B and 21 for Mamba-2 8B. |
| 4 | Billions of pretraining tokens | Exact match for each domain and topology at OLMo-2 7B block 12, rank 16 | Same panel averages as Figure 3. The overall Dual mean at 210B is 82.0%. |
| 5 | Test, new names or paraphrase | Each domain's mean over seven topologies | Rank 16. Llama 8B and its random control use block 12, Llama 70B uses 30 and Mamba uses 21. The shifts reuse each fitted probe and its original validation thresholds. The random control has only a test score. |
| 6 | Rank | Each domain's mean over seven topologies | Use the parameters column for the horizontal axis. At rank 16, Dual reaches 85.5% and 84.6% at the same fixed blocks as Figure 3. These values differ from maxima over test layers. |
| 7 | Completed model block | Continuous composition scores by domain, topology and hop count | Only Dual, rank 16. Average 2, 3 and 4 hops equally, using held-out mixed relation sequences and nonempty gold answers. The report identifies descriptive peaks of the averaged curves. |

The five domains are Social, Family, Math, Spatial and Transport. Each domain and topology receives equal weight. Categories are averaged separately within each optimization seed before computing means across seeds 0, 1 and 2. Figure 6 uses the minimum and maximum of those three means. Other panels use the sample standard deviation. The CSV keeps the original statistics before any clipping for display.

`scores.csv` contains 16,060 rows in percentages. `sources.json` identifies the final PDF and source records by SHA-256. The relative paths in that file identify the original research archives. This script reads only the local CSV and its manifest.

The optional output has 2,580 rows. They include 2,392 distinct plotted results and 188 additional overall means for Figures 3 and 4. Figure 5 reuses four test scores across panels. The model IDs `llama`, `llama70b`, `llama8b_random`, `mamba2_8b` and `olmo2_7b` identify the backbones and random control.
