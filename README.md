# SlideWAS

Slide-wide association studies: phenome-wide association scans of whole-slide images on a label-free tile
vocabulary.

1. **Code once, without labels.** A codebook fitted once, with no phenotype, codes every tile's CONCH v1.5
   embedding into a 3-byte product-quantization string (3 bytes instead of about 3 KB).
2. **Count.** A patient is the share of their tiles in each string. Shares sum to 1, so every patient has one vote.
3. **Scan any trait.** For a binary, continuous or survival trait, every string is tested for enrichment or
   depletion, as a GWAS tests each variant. The null permutes the trait within site and is computed analytically
   by a saddlepoint approximation.

This repository holds the code behind the paper, together with its finished figures and the source data of its
figures and tables.

## Layout

| Path | Contents |
|---|---|
| `src/slidewas/` | Library: strings and shares, association statistics, saddlepoint null, exact permutation test, agreement with other encoders |
| `src/slidewas/steps/` | One module per analysis step. Each writes one new output directory under `$S` and never overwrites an existing one |
| `src/aim1/` | The modules of the upstream pipeline that SlideWAS imports: seeds, site folds, label rules, and the mean-pooling and ABMIL baselines (see below) |
| `configs/` | `pilot.yaml` (every constant of SlideWAS), `aim1.yaml` (the settings of `src/aim1`) and `env.sh` (paths and environment) |
| `paper/figures/` | The finished figures (PDF, PNG) and their source data (`*-source-data.tsv`) |
| `paper/tables/` | The source data of the tables |
| `tests/` | pytest suite |

## Installation

Python 3.11 with the pinned packages:

    pip install -r requirements.lock

Or build the Docker image, which installs the same environment and runs the test suite as its last step:

    docker build -t slidewas .

The steps that read slide images, embed tiles, train the baselines or run the exact permutation test on a GPU
also need PyTorch 2.11, openslide-python 1.4.6, h5py 3.16 and [Trident](https://github.com/mahmoodlab/TRIDENT)
(commit `f3eb7f3`): `x4_tiles`, `x8_controls`, `x8_referees`, `x11_attention`, `x12_abmil`, `x12_exact`,
`x12_mean`, `x12_tiles`, `x13_line`, `x17_embed`, `x18_embed`, `x20_exact`, `x21_external`, `x22_exact`,
`x23_line_continuous`, `x28_kmeans`, and the tile panels of `fig1_overview` and `fig5_histology`. Reading the Excel
label tables (`x12_labels`, `x21_external`) needs openpyxl 3.1.5. The Leiden clustering of `x30_hpl codes` needs
igraph 1.0.0 and leidenalg 0.12.0.

## Data

Every input and output lies below one data root, `$SLIDEWAS_DATA` (default: `data/` in this repository). Set it
and source the environment before running anything:

    export SLIDEWAS_DATA=/path/to/data
    source configs/env.sh

The layout below the data root is described in `configs/env.sh`. The inputs are the tile embeddings of each cohort
(CONCH v1.5 and the other encoders, extracted with Trident), the patient bags and site folds, and public label
tables. The cohorts are TCGA-BRCA, CPTAC-BRCA, BCNB, HEROHE, CAMELYON16 and CAMELYON17. The label tables are the
TCGA-BRCA clinical table, TCGA-CDR, the PanCanAtlas EB++ expression matrix and ABSOLUTE purity calls, the MC3
somatic mutation calls, the histology re-review of Thennavan et al. (Data S1), and the cBioPortal CPTAC-BRCA
(2020) clinical data. None of these data are redistributed here.

`src/aim1` is a copy of the modules of the upstream pipeline (tiling, bags, folds, labels and the mean-pooling and
ABMIL baselines) that the SlideWAS code imports. Only the functions that SlideWAS calls are supported, with the
settings in `configs/aim1.yaml`.

## Running

    source configs/env.sh
    $PY -m pytest -q tests          # unit tests; -m integration runs the tests that need the data under $S
    $PY -m slidewas.steps.<step>    # one analysis step; its docstring gives its arguments and outputs

Each step reads the outputs of earlier steps from `$S` and stops if one is missing. In order:

| Stage | Steps |
|---|---|
| Strings and code length | `x4_strings`, `x4_tiles`, `x8_referees`, `x5_capq`, `x6_opq_frontier`, `x8_coverage`, `x8_purity`, `x8_checks`, `x8_controls` |
| Labels and the scan | `x12_labels`, `x13_line`, `x23_line_continuous`, `x9_permtest`, `x12_phewas`, `x12_exact`, `x12_replication`, `x12_null_rules` |
| Prediction and baselines | `x10_tasks`, `x10_summary`, `x11_attention`, `x11_overlap`, `x11_site`, `x12_mean`, `x12_abmil`, `x12_cost` |
| Summaries, concordance and external cohorts | `x12_summary`, `x12_tiles`, `x13_summary`, `x25_splithalf`, `x21_external`, `x31_associations` |
| Codebooks fitted on other studies | `x14_fit`, `x14_verdict`, `x14_intervals`, `x14_reference`, `x15_seed2`, `x15_compare` |
| Tile orientation | `x17_embed`, `x17_agree`, `x17_mirror`, `x18_embed`, `x18_codes`, `x18_eval`, `x18_compare`, `x16_reference`, `x18_reference` |
| Somatic mutations | `x20_mutations`, `x20_exact`, `x20_summary` |
| Gene expression | `x22_expression`, `x22_summary`, `x22_exact`, `x22_splithalf`, `x22_timing`, `x27_adjusted` |
| Other encoders, k-means and HPL clusters | `x24_encoder`, `x28_kmeans`, `x30_hpl` |
| Figures and tables | `fig1_overview` to `fig6_expression`, `ed1_length`, `ed2_external`, `ed3_orientation`, `ed_site`, `ed4_stability`, `x20_figure`, `tables` |

The figure and table steps write to `paper/figures` and `paper/tables`. The modules `x1_bits`, `x2_codeword_swas`,
`x2_figure`, `x4_census` and `x26_subsample` hold helpers and plot styles that the steps above import.

## Outputs

Every step writes to `$S` (`$SLIDEWAS_DATA/slidewas/pilot/v2`). A step refuses to overwrite an existing output
directory, and every output has a `.provenance.json` beside it with the code commit, the config hash, the input
hashes and the command.
