#!/usr/bin/env bash
set -eo pipefail
source /opt/gsenv/bin/activate

CODE=/mnt/c/Users/28943/Documents/Codex/2026-10-22/github-geometry-splatting-research/work/repo/unified_geometry_gs
RUN=/opt/geometry-compare-assets/unified_geometry_gs/output_compare/baseline_rebuild_20261129_172156/scan114
GT=/opt/geometry-compare-assets/unified_geometry_gs/dtu_eval/Offical_DTU_Dataset
P5=/opt/geometry-compare-assets/unified_geometry_gs/output_compare/ggs_pipeline/scan114/recon_aligned.ply
cd "$CODE"

python -c 'import sklearn, sklearn.neighbors; print("scikit-learn", sklearn.__version__)' | tee "$RUN/eval_environment.txt"
mv "$RUN/base_eval0" "$RUN/base_eval0_failed_missing_sklearn"
cp "$RUN/base_eval.log" "$RUN/base_eval0_failed_missing_sklearn/parent.log"

python evaluate_dtu_mesh.py -m "$RUN/model" --iteration 30000 --DTU "$GT" \
  --mesh_path "$RUN/mesh8/recon_post.ply" --out_dir "$RUN/base_eval0" --eval_seed 0 \
  2>&1 | tee "$RUN/base_eval.log"

mkdir "$RUN/p5_eval0"
printf '%q ' python dtu_eval/eval.py --mode mesh --scan 114 --dataset_dir "$GT" --data "$P5" --vis_out_dir "$RUN/p5_eval0" --seed 0 > "$RUN/p5_eval.command"
python dtu_eval/eval.py --mode mesh --scan 114 --dataset_dir "$GT" \
  --data "$P5" --vis_out_dir "$RUN/p5_eval0" --seed 0 \
  2>&1 | tee "$RUN/p5_eval.log"

echo "SCAN114_EVAL_COMPLETE $RUN"
