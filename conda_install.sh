#!/usr/bin/bash

# Install spaSED and its dependencies into a conda environment.
#
# Run this script from the repository root (the directory containing this
# script and pyproject.toml). The speculator package, needed only to train
# new networks, is installed from $SPECULATOR_DIR if that directory exists
# (default: ~/software/speculator).

CODEDIR=$PWD
cd "$CODEDIR"
SPECULATOR_DIR="${SPECULATOR_DIR:-$HOME/software/speculator}"

# ---------- 1. Install FSPS from source (to get data files) ----------
if [ ! -d "$CODEDIR/fsps" ]; then
    git clone https://github.com/cconroy20/fsps.git
fi
export SPS_HOME="$CODEDIR/fsps"

# ---------- 2. Create conda environment and install everything --------
# environment.yml installs:
#   - core compiled libraries (numpy, scipy, astropy, h5py, matplotlib)
#   - tensorflow (for speculator)
#   - spaSED (editable, from .)
conda env create -f environment.yml -n spased
conda activate spased

# ---------- 3. speculator (editable, from $SPECULATOR_DIR) ------------
if [ -d "$SPECULATOR_DIR" ]; then
    conda run -n spased pip install -e "$SPECULATOR_DIR"
else
    echo "speculator not found at $SPECULATOR_DIR; skipping (only needed for training)."
    echo "Clone it with: git clone https://github.com/justinalsing/speculator.git $SPECULATOR_DIR"
fi

echo ""
echo "Done. Activate the environment with:"
echo "  conda activate spased"
echo ""
echo "Add this to your shell profile:"
echo "  export SPS_HOME=$SPS_HOME"
