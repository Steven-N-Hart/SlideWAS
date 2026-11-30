# Source before every command:  source configs/env.sh
#
# SLIDEWAS_DATA is the data root. Set it before sourcing this file (the default is data/ in this repository).
# Below it:
#   aim1/              the inputs: packed tile embeddings and their index per cohort and encoder (aim1/packed/v1),
#                      bags (aim1/bags/v1), label tables (aim1/labels/v1), site folds (aim1/splits/v1),
#                      slide manifests (aim1/manifests/v1) and the baseline predictions (aim1/predictions/v2)
#   labels/            public label tables (PanCanAtlas, MC3, cBioPortal CPTAC-BRCA)
#   bcnb/              the BCNB clinical table
#   slidewas/pilot/v2  $S, where every step writes its output directory
SLIDEWAS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SLIDEWAS_DATA="${SLIDEWAS_DATA:-$SLIDEWAS_ROOT/data}"
export S="$SLIDEWAS_DATA/slidewas/pilot/v2"
# The Python environment pinned in requirements.lock (Python 3.11).
export PY="${PY:-python}"
export PYTHONPATH="$SLIDEWAS_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="${TMPDIR:-$SLIDEWAS_DATA/tmp}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SLIDEWAS_DATA/cache/matplotlib}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
