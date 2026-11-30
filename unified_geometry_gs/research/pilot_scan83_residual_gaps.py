"""Trace and repair remaining enclosed gaps in scan83's directed-patch mesh."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d
from scipy.ndimage import binary_dilation, binary_fill_holes, label

from pilot_baseline_face_patch import MESHES, build_scene, cast, rays_for_view
from pilot_face_rim_extension import extend_small_gaps, supported_plane
from pilot_scan83_mesh_blocks import read_mesh


def face_crop(width):
    scale = width / 950
    return np.s_[round(172*scale):round(388*scale), round(145*scale):round(317*scale)]


def append_faces(mesh, donor, face_ids):
    if not face_ids:
        return mesh
    faces = np.asarray(donor.triangles)[sorted(face_ids)]
    vertices, inverse = np.unique(faces, return_inverse=True)
    patch = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(donor.vertices)[vertices]),
        o3d.utility.Vector3iVector(inverse.reshape(-1, 3)))
    patch.vertex_colors = o3d.utility.Vector3dVector(np.asarray(donor.vertex_colors)[vertices])
    patch.compute_vertex_normals()
    return mesh + patch


def direct_residual(mesh, donors, camera, width):
    """Prefer complete donor coverage, with four-sided same-layer rim support."""
    rays = rays_for_view(camera, width=width)
    crop = face_crop(width)
    target, _ = cast(build_scene(mesh), rays)
    seen = np.isfinite(target)
    groups, _ = label(binary_fill_holes(seen) & ~seen)
    raw = [cast(build_scene(donor), rays) for donor in donors]
    selected = [set() for _ in donors]
    audit = []
    for group in np.unique(groups[crop]):
        if group == 0:
            continue
        row = {"group": int(group)}
        hole = groups == group
        py, px = np.nonzero(hole)
        row["pixels"] = len(px)
        audit.append(row)
        if len(px) > 12*(width//950)**2 or any(
                ((p < s.start) | (p >= s.stop)).any() for p, s in zip((py, px), crop)):
            row["status"] = "large or outside face region"
            continue
        ry, rx = np.nonzero(binary_dilation(hole, iterations=2) & seen)
        cx, cy = px.mean(), py.mean()
        design = np.column_stack((rx-cx, ry-cy, np.ones(len(rx))))
        if len(rx) < 8:
            row["status"] = "insufficient visible rim"
            continue
        fitted, _ = supported_plane(design, target[ry, rx], .003, dominant_rim=True)
        if fitted is None:
            row["status"] = "no consistent four-sided rim"
            continue
        field = np.column_stack((px-cx, py-cy, np.ones(len(px)))) @ fitted
        for idx, (depth, ids) in enumerate(raw):
            donor_depth = depth[py, px]
            if (field > 0).all() and np.all(np.abs(donor_depth - 1/field) <= .004):
                selected[idx].update(int(i) for i in ids[py, px])
                row["status"] = f"accepted donor {8+4*idx}"
                break
        else:
            row["status"] = "no donor covers the full gap on the supported layer"
    for donor, face_ids in zip(donors, selected):
        mesh = append_faces(mesh, donor, face_ids)
    return mesh, {"faces_by_band": [len(ids) for ids in selected], "components": audit}


def coverage_trace(before, after, baseline, donors, camera, width):
    rays = rays_for_view(camera, width=width)
    crop = face_crop(width)
    target = np.isfinite(cast(before, rays)[0])
    output = np.isfinite(cast(after, rays)[0])[crop]
    ref = np.isfinite(cast(baseline, rays)[0])[crop]
    d8, d12 = [np.isfinite(cast(donor, rays)[0])[crop] for donor in donors]
    enclosed = (binary_fill_holes(target) & ~target)[crop]
    missing = ref & ~target[crop]
    groups, _ = label(enclosed)
    return {"missing_before": int(missing.sum()), "missing_after": int((ref & ~output).sum()),
            "lost": int((target[crop] & ~output).sum()),
            "enclosed": int((missing & enclosed).sum()),
            "enclosed_components": int(len(np.unique(groups[missing & enclosed]))),
            "not_enclosed": int((missing & ~enclosed).sum()),
            "raw_donor_8_or_12": int((missing & (d8 | d12)).sum()),
            "raw_donor_8_or_12_enclosed": int((missing & enclosed & (d8 | d12)).sum()),
            "no_raw_donor": int((missing & ~(d8 | d12)).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dense", action="store_true", help="Also search at 2850 pixels.")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    camera_path = MESHES / "ggs_pipeline/scan83/cameras.json"
    camera = next(c for c in json.loads(camera_path.read_text()) if c["img_name"] == "0000")
    base = read_mesh(args.donors / "recon_post.ply")
    donors = [read_mesh(args.donors / name)
              for name in ("local_donor_8.ply", "local_donor_fallback.ply")]
    started = perf_counter()
    result = base
    stages = []
    for width in ((2850, 1900, 950) if args.dense else (1900, 950)):
        result, audit = direct_residual(result, donors, camera, width)
        result, rim = extend_small_gaps(result, camera, face_crop(width), width=width,
                                        max_pixels=12*(width//950)**2, dominant_rim=True)
        stages.append(dict(width=width, donor=audit, rim=rim))
    elapsed = perf_counter()-started
    if not o3d.io.write_triangle_mesh(str(args.out / "recon_post.ply"), result):
        raise OSError("Mesh save failed")
    # The baseline only enters here, after construction of the mesh.
    ref = build_scene(read_mesh(MESHES / "ggs_baseline/scan83/recon_post.ply"))
    scenes = [build_scene(m) for m in (base, result)]
    donor_scenes = [build_scene(m) for m in donors]
    trace = {width: coverage_trace(*scenes, ref, donor_scenes, camera, width)
             for width in (950, 1900, 2375, 2850)}
    receipt = dict(seconds=elapsed, stages=stages, trace=trace,
                   triangles_added=len(result.triangles)-len(base.triangles))
    (args.out/"receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({key: val for key, val in receipt.items() if key != "stages"}))


if __name__ == "__main__":
    main()
