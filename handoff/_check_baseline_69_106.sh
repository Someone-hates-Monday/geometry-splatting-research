#!/usr/bin/env bash
set -eo pipefail
cd /mnt/c/Users/Someone/Desktop/SuGaR-main/unified_geometry_gs
python3 - <<'PY'
import json
from pathlib import Path
root = Path("output_compare/baseline_rebuild_20261129_164730")
for s in ("scan69", "scan106"):
    d = root / s
    assert (d / "model/cfg_args").is_file()
    cams = d / "model/cameras.json"
    print(s, "cameras", cams.is_file())
    train = (d / "train.log").read_text(errors="replace")
    extract = (d / "extract.log").read_text(errors="replace")
    assert "Training complete" in train
    assert "trunc_voxel_multiplier=8" in extract or "--trunc_voxel_multiplier 8" in extract or "trunc_voxel_multiplier=8.0" in extract
    base = json.loads((d / "base_eval0/vis/results.json").read_text())
    p5 = json.loads((d / "p5_eval0/results.json").read_text())
    rec = json.loads((d / "base_eval0/eval_receipt.json").read_text())
    for obj in (base, p5):
        assert obj["eval_seed"] == 0
        assert abs(obj["overall"] - (obj["mean_d2s"] + obj["mean_s2d"]) / 2) < 1e-12
    assert rec["returncode"] == 0 and rec["eval_seed"] == 0
    print(s, "checklist_ok", "overall_base", base["overall"], "overall_p5", p5["overall"])
pipe = Path("output_compare/ggs_pipeline/scan118/recon_aligned.ply")
photos = Path("/mnt/c/Users/Someone/Desktop/SuGaR-main/dtu/DTU/scan118")
print("scan118_ply", pipe.is_file(), "scan118_photos", photos.is_dir())
PY
