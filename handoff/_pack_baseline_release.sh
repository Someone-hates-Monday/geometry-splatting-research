#!/usr/bin/env bash
# Pack the three finished baseline scenes for a new GitHub Release.
# Does not touch research-assets-2026-11-15.
set -eo pipefail
ROOT=/mnt/c/Users/Someone/Desktop/SuGaR-main
BASE="$ROOT/unified_geometry_gs/output_compare/baseline_rebuild_20261129_164730"
OUT="$ROOT/handoff/baseline_rebuild_20261129_assets"
rm -rf "$OUT"
mkdir -p "$OUT"
python3 - <<'PY'
import hashlib, json, os, zipfile
from pathlib import Path
root = Path("/mnt/c/Users/Someone/Desktop/SuGaR-main")
base = root / "unified_geometry_gs/output_compare/baseline_rebuild_20261129_164730"
out = root / "handoff/baseline_rebuild_20261129_assets"
rels = [
    "model/cfg_args",
    "model/cameras.json",
    "model/chkpnt30000.pth",
    "model/point_cloud/iteration_30000/point_cloud.ply",
    "mesh8/recon_post.ply",
    "base_eval0/recon_aligned.ply",
    "base_eval0/eval_receipt.json",
    "base_eval0/vis/results.json",
    "p5_eval0/results.json",
    "train.log",
    "extract.log",
    "base_eval.log",
    "p5_eval.log",
]
entries = []
for scan in ("scan69", "scan106", "scan118"):
    zpath = out / f"{scan}_baseline_rebuild_20261129.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
        for rel in rels:
            src = base / scan / rel
            if not src.is_file():
                raise SystemExit(f"missing {src}")
            arc = f"baseline_rebuild_20261129_164730/{scan}/{rel}"
            zf.write(src, arc)
            h = hashlib.sha256(src.read_bytes()).hexdigest()
            entries.append({
                "scan": scan,
                "relpath": rel.replace("\\", "/"),
                "bytes": src.stat().st_size,
                "sha256": h,
                "zip": zpath.name,
            })
    zh = hashlib.sha256(zpath.read_bytes()).hexdigest()
    print(scan, zpath.stat().st_size, zh)
    entries.append({"scan": scan, "relpath": zpath.name, "bytes": zpath.stat().st_size, "sha256": zh, "zip": zpath.name, "kind": "archive"})
man = {
    "run": "baseline_rebuild_20261129_164730",
    "scenes": ["scan69", "scan106", "scan118"],
    "note": "New release only. Does not modify research-assets-2026-11-15.",
    "entries": entries,
}
(out / "ASSET_MANIFEST.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
print("manifest", out / "ASSET_MANIFEST.json")
PY
