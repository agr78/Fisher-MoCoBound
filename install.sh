#!/usr/bin/env bash
# Creates and activates the `fishermocobound` environment and records the data paths: `source ./install.sh`
# (a CUDA build of PyTorch is picked by pip for the machine's driver; see https://pytorch.org for other builds)
conda create -y -n fishermocobound python=3.10 || return
conda activate fishermocobound || return
pip install -r requirements.txt || return

# Data paths, asked once here and exported on every activation of the environment (Enter keeps the default)
ask() { local v=$1 d=$2 a; read -r -e -p "$3 [${!v:-$d}]: " a; export "$v=${a:-${!v:-$d}}"; }
ask FMB_DATA "$PWD/datasets" "fastMRI, Calgary-Campinas, WestChina, MR-ART and ds004332, FMB_DATA"
ask FMB_PMOC3D "$PWD/datasets/PMoC3D" "PMoC3D, FMB_PMOC3D"
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d" &&
printf 'export FMB_DATA=%q FMB_PMOC3D=%q\n' "$FMB_DATA" "$FMB_PMOC3D" >| "$CONDA_PREFIX/etc/conda/activate.d/fishermocobound_paths.sh" &&
echo "Paths saved to $CONDA_PREFIX/etc/conda/activate.d/fishermocobound_paths.sh (edit that file to change them)."
