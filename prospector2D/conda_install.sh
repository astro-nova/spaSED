#!/usr/bin/bash

# Install Prospector 2D and its dependencies into a conda environment.
#
# Run this script from the prospector2D/ directory (the one containing
# this script and pyproject.toml).  The speculator package is expected
# to live at ../speculator/ relative to this directory.

CODEDIR=$PWD
cd "$CODEDIR"

# ---------- 1. Install FSPS from source (to get data files) ----------
if [ ! -d "$CODEDIR/fsps" ]; then
    git clone https://github.com/cconroy20/fsps.git
fi
export SPS_HOME="$CODEDIR/fsps"

# ---------- 2. Create conda environment and install everything --------
# environment.yml installs:
#   - core compiled libraries (numpy, scipy, astropy, h5py, matplotlib)
#   - tensorflow (for speculator)
#   - speculator (editable, from ../speculator)
#   - prospector 2D (editable, from .)
conda env create -f environment.yml -n prospector2d
conda activate prospector2d

echo ""
echo "Done. Activate the environment with:"
echo "  conda activate prospector2d"
echo ""
echo "Add this to your shell profile:"
echo "  export SPS_HOME=$SPS_HOME"
