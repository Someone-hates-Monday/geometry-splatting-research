"""Test the automatic rear-layer repair on fixed views of additional DTU scenes."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d
from scipy.ndimage import binary_fill_holes

from pilot_baseline_face_patch import MESHES, build_scene, cast, rays_for_view, save_comparison
from pilot_face_rim_extension import extend_small_gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    scene_name = f"scan{args.scan}"
    native = MESHES / "ggs_pipeline" / scene_name
    reference = MESHES / "ggs_baseline" / scene_name
    cameras = {c["img_name"]: c for c in json.loads((native/"cameras.json").read_text())}
    reference_cameras = {c["img_name"]: c for c in json.loads((reference/"cameras.json").read_text())}
    for name in ("0000", "0008"):
        for field in ("width", "height", "fx", "fy", "position", "rotation"):
            if not np.allclose(cameras[name][field], reference_cameras[name][field], atol=1e-6):
                raise ValueError(f"Camera mismatch on {scene_name}/{name}: {field}")
    before_path, reference_path = native/"recon_post.ply", reference/"recon_post.ply"
    original = o3d.io.read_triangle_mesh(str(before_path))
    baseline = o3d.io.read_triangle_mesh(str(reference_path))
    if not len(original.triangles) or not len(baseline.triangles):
        raise ValueError("Both input meshes must contain faces")
    output = args.out/"recon_post.ply"
    result = original
    stages = []
    for width in (1900, 950):
        camera = cameras["0000"]
        height = round(width*camera["height"]/camera["width"])
        start = perf_counter()
        result, stats = extend_small_gaps(
            result, camera, np.s_[4:height-4, 4:width-4], width=width,
            max_pixels=12*(width//950)**2, rear_layer=True)
        stages.append(dict(width=width, seconds=perf_counter()-start, **stats))
    if not o3d.io.write_triangle_mesh(str(output), result):
        raise OSError(output)

    scenes = [build_scene(m) for m in (baseline, original, result)]
    checks = {}
    for view, widths in (("0000", (950, 1425, 1900)), ("0008", (1425,))):
        for width in widths:
            rays = rays_for_view(cameras[view], width=width)
            ref, old, new = [cast(scene, rays)[0] for scene in scenes]
            supported = np.isfinite(ref)
            seen, after = np.isfinite(old), np.isfinite(new)
            closed = binary_fill_holes(seen) & ~seen
            checks[f"{view}_{width}"] = {
                "baseline_supported_before": int((supported & ~seen).sum()),
                "baseline_supported_after": int((supported & ~after).sum()),
                "enclosed_before": int(closed.sum()),
                "enclosed_after": int((binary_fill_holes(after) & ~after).sum()),
                "new_coverage_outside_baseline": int((~supported & ~seen & after).sum()),
                "newly_uncovered": int((seen & ~after).sum()),
                "existing_depth_moved_forward_over_quarter_voxel":
                    int((seen & (new < old-.0005)).sum()),
            }
    receipt = {"scan": args.scan, "stages": stages, "checks": checks,
               "added_triangles": len(result.triangles)-len(original.triangles)}
    (args.out/"receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    save_comparison((reference_path, before_path, output), cameras["0000"],
                    args.out/"comparison.png", middle_label="四体素网格", final_label="自动后层修补")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
