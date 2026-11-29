#!/usr/bin/env bash
# Ours: baseline rebuild scan69 then scan106. Do not touch pipeline dirs.
set -eo pipefail
cd /mnt/c/Users/Someone/Desktop/SuGaR-main/unified_geometry_gs
source /home/someone/miniconda3/etc/profile.d/conda.sh
conda activate uggs
export DTU_ROOT="${DTU_ROOT:-/mnt/c/Users/Someone/Desktop/SuGaR-main/dtu/DTU}"
export GT="${GT:-dtu_eval/Offical_DTU_Dataset}"
STAMP=$(date +%Y%m%d_%H%M%S)
ROOT_RUN="output_compare/baseline_rebuild_${STAMP}"
mkdir -p "$ROOT_RUN"
echo "$STAMP" > "$ROOT_RUN/STAMP.txt"
echo "stamp=$STAMP" | tee "$ROOT_RUN/queue.log"

for SCAN in scan69 scan106; do
  echo "===== precheck $SCAN $(date -u) =====" | tee -a "$ROOT_RUN/queue.log"
  test -d "$DTU_ROOT/$SCAN"
  test -f "output_compare/ggs_pipeline/$SCAN/recon_aligned.ply"
  RUN="$ROOT_RUN/$SCAN"
  mkdir "$RUN"
  echo "===== train $SCAN $(date -u) =====" | tee -a "$ROOT_RUN/queue.log"
  python train.py -s "$DTU_ROOT/$SCAN" -m "$RUN/model" -r 2 \
    --iterations 30000 --checkpoint_iterations 30000 --use_decoupled_appearance 3 \
    --lambda_depth_normal 0.05 --lambda_multi_view_ncc 0.6 \
    --lambda_multi_view_geo 0.02 --multi_view_ncc_views 1 --ncc_mask_thresh 0.9 \
    2>&1 | tee "$RUN/train.log"
  echo "===== extract $SCAN $(date -u) =====" | tee -a "$ROOT_RUN/queue.log"
  python mesh_extract.py -m "$RUN/model" --iteration 30000 --voxel_size 0.002 \
    --trunc_voxel_multiplier 8 --depth_max 8 --num_cluster 1 --write_dir "$RUN/mesh8" \
    2>&1 | tee "$RUN/extract.log"
  echo "===== eval baseline $SCAN $(date -u) =====" | tee -a "$ROOT_RUN/queue.log"
  python evaluate_dtu_mesh.py -m "$RUN/model" --iteration 30000 --DTU "$GT" \
    --mesh_path "$RUN/mesh8/recon_post.ply" --out_dir "$RUN/base_eval0" --eval_seed 0 \
    2>&1 | tee "$RUN/base_eval.log"
  echo "===== reeval pipeline $SCAN $(date -u) =====" | tee -a "$ROOT_RUN/queue.log"
  mkdir "$RUN/p5_eval0"
  python dtu_eval/eval.py --mode mesh --scan "${SCAN#scan}" --dataset_dir "$GT" \
    --data "output_compare/ggs_pipeline/$SCAN/recon_aligned.ply" \
    --vis_out_dir "$RUN/p5_eval0" --seed 0 \
    2>&1 | tee "$RUN/p5_eval.log"
  echo "===== done $SCAN $(date -u) =====" | tee -a "$ROOT_RUN/queue.log"
done
echo "===== queue complete $(date -u) =====" | tee -a "$ROOT_RUN/queue.log"
