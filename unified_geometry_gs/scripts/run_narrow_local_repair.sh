#!/usr/bin/env bash
# Train one narrow-band GGS model, then extract once with local 8-voxel repair.
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: bash scripts/run_narrow_local_repair.sh <scene_dir> <new_model_dir> <new_mesh_dir>" >&2
  exit 1
fi

scene="$(realpath "$1")"
model="$(realpath -m "$2")"
mesh="$(realpath -m "$3")"
if [[ ! -d "$scene" || -e "$model" || -e "$mesh" || "$model" == "$mesh" ||
      "$mesh" == "$model/"* || "$model" == "$mesh/"* ]]; then
  echo "Provide an existing scene and two distinct, unused output paths." >&2
  exit 1
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-python}"
"$python_bin" train.py -s "$scene" -m "$model" -r 2 --use_decoupled_appearance 3 \
  --iterations 30000 --lambda_depth_normal 0
"$python_bin" mesh_extract.py -m "$model" --iteration 30000 \
  --write_dir "$mesh" --trunc_voxel_multiplier 4 --repair_holes
