#!/usr/bin/env bash
set -eo pipefail
source /opt/gsenv/bin/activate

CODE=/mnt/c/Users/28943/Documents/Codex/2026-10-22/github-geometry-splatting-research/work/repo/unified_geometry_gs
ASSETS=/opt/geometry-compare-assets
SCAN=scan114
DTU_ROOT="$ASSETS/dtu/DTU"
GT="$ASSETS/unified_geometry_gs/dtu_eval/Offical_DTU_Dataset"
P5="$ASSETS/unified_geometry_gs/output_compare/ggs_pipeline/$SCAN/recon_aligned.ply"
RUN="$ASSETS/unified_geometry_gs/output_compare/baseline_rebuild_$(date +%Y%m%d_%H%M%S)/$SCAN"
mkdir -p "$RUN"
printf '%s\n' "$RUN" > /opt/scan114_baseline_current_run.txt
cd "$CODE"

for required in "$DTU_ROOT/$SCAN/images" "$DTU_ROOT/$SCAN/sparse/0" "$GT/Calibration/cal18" "$GT/ObsMask/ObsMask114_10.mat" "$GT/ObsMask/Plane114.mat" "$GT/Points/stl/stl114_total.ply" "$P5"; do
    test -e "$required" || { echo "Missing input: $required" >&2; exit 1; }
done

printf 'CODE=%s\nRUN=%s\nDTU_ROOT=%s\nGT=%s\nP5=%s\n' "$CODE" "$RUN" "$DTU_ROOT" "$GT" "$P5" | tee "$RUN/paths.txt"
git rev-parse HEAD > "$RUN/source_commit.txt"
python -c 'import sys,torch,open3d; print("Python",sys.version); print("PyTorch",torch.__version__); print("Open3D",open3d.__version__); print("CUDA",torch.cuda.get_device_name(0))' > "$RUN/environment.txt"

printf '%q ' python train.py -s "$DTU_ROOT/$SCAN" -m "$RUN/model" -r 2 --iterations 30000 --save_iterations 30000 --checkpoint_iterations 30000 --use_decoupled_appearance 3 --lambda_depth_normal 0.05 --lambda_multi_view_ncc 0.6 --lambda_multi_view_geo 0.02 --multi_view_ncc_views 1 --ncc_mask_thresh 0.9 > "$RUN/train.command"
python train.py -s "$DTU_ROOT/$SCAN" -m "$RUN/model" -r 2 \
  --iterations 30000 --save_iterations 30000 --checkpoint_iterations 30000 --use_decoupled_appearance 3 \
  --lambda_depth_normal 0.05 --lambda_multi_view_ncc 0.6 \
  --lambda_multi_view_geo 0.02 --multi_view_ncc_views 1 --ncc_mask_thresh 0.9 \
  2>&1 | tee "$RUN/train.log"
test -s "$RUN/model/point_cloud/iteration_30000/point_cloud.ply"

printf '%q ' python mesh_extract.py -m "$RUN/model" --iteration 30000 --voxel_size 0.002 --trunc_voxel_multiplier 8 --depth_max 8 --num_cluster 1 --write_dir "$RUN/mesh8" > "$RUN/extract.command"
python mesh_extract.py -m "$RUN/model" --iteration 30000 --voxel_size 0.002 \
  --trunc_voxel_multiplier 8 --depth_max 8 --num_cluster 1 --write_dir "$RUN/mesh8" \
  2>&1 | tee "$RUN/extract.log"
test -s "$RUN/mesh8/recon_post.ply"

printf '%q ' python evaluate_dtu_mesh.py -m "$RUN/model" --iteration 30000 --DTU "$GT" --mesh_path "$RUN/mesh8/recon_post.ply" --out_dir "$RUN/base_eval0" --eval_seed 0 > "$RUN/base_eval.command"
python evaluate_dtu_mesh.py -m "$RUN/model" --iteration 30000 --DTU "$GT" \
  --mesh_path "$RUN/mesh8/recon_post.ply" --out_dir "$RUN/base_eval0" --eval_seed 0 \
  2>&1 | tee "$RUN/base_eval.log"

mkdir "$RUN/p5_eval0"
printf '%q ' python dtu_eval/eval.py --mode mesh --scan 114 --dataset_dir "$GT" --data "$P5" --vis_out_dir "$RUN/p5_eval0" --seed 0 > "$RUN/p5_eval.command"
python dtu_eval/eval.py --mode mesh --scan 114 --dataset_dir "$GT" \
  --data "$P5" --vis_out_dir "$RUN/p5_eval0" --seed 0 \
  2>&1 | tee "$RUN/p5_eval.log"

echo "SCAN114_BASELINE_COMPLETE $RUN"
