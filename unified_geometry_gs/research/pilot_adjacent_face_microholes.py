"""Close residual mesh microholes with compatible surrounding faces."""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.ndimage import label

from pilot_baseline_face_patch import MESHES, build_scene, cast, rays_for_view, save_comparison
from pilot_clipped_seam_patch import triangulate_loop
from pilot_topology_guided_patch import small_loops


def boundary_with_owners(faces):
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    ordered = np.sort(directed, axis=1).astype(np.uint64)
    keys = (ordered[:, 0] << 32) | ordered[:, 1]
    _, first, counts = np.unique(keys, return_index=True, return_counts=True)
    rows = first[counts == 1]
    return directed[rows], rows % len(faces)


def close_residual(mesh, h, all_small_loops=False):
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    edges, owners = boundary_with_owners(faces)
    owner = {tuple(edge): i for edge, i in zip(edges, owners)}
    mesh.compute_triangle_normals()
    normals = np.asarray(mesh.triangle_normals)
    loops = list(small_loops(vertices, edges, h))
    accepted = []
    for loop in loops:
        points = vertices[loop]
        centered = points - points.mean(axis=0)
        _, _, basis = np.linalg.svd(centered, full_matrices=False)
        if not all_small_loops and np.abs(centered @ basis[2]).max() > .5*h:
            continue
        seam = zip(np.roll(loop,-1), loop)
        nearby = normals[[owner[(a,b)] for a,b in seam]]
        direction = nearby.mean(axis=0)
        length = np.linalg.norm(direction)
        if not all_small_loops and (length < .8 or (nearby @ (direction/length) < .65).any()):
            continue
        local = triangulate_loop(centered @ basis[:2].T)
        if local is None:
            continue
        candidates = loop[local]
        tri = vertices[candidates]
        cross = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
        area = np.linalg.norm(cross, axis=1)
        if np.any(area <= np.finfo(float).eps * h*h):
            continue
        if not all_small_loops and ((cross @ (direction/length))/area < .65).any():
            continue
        accepted.append(candidates)
    return np.concatenate([faces, *accepted]), len(loops), len(accepted)


def visibility(paths, camera, label_name, crop, view_grid):
    reference, before, after = [
        np.isfinite(cast(build_scene(o3d.io.read_triangle_mesh(str(path))),
                         rays_for_view(camera, **view_grid))[0])[crop] for path in paths
    ]
    missing = reference & ~before
    groups, count = label(missing, structure=np.ones((3,3), dtype=int))
    sizes = np.bincount(groups[missing], minlength=count + 1)
    covered = np.bincount(groups[missing & after], minlength=count + 1)
    return label_name, {
        "missing_before": int(missing.sum()),
        "recovered": int((missing & after).sum()),
        "lost": int((before & ~after).sum()),
        "components_fully_recovered": int(((sizes > 0) & (covered == sizes)).sum()),
        "components_partially_recovered": int(((covered > 0) & (covered < sizes)).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--all-small-loops", action="store_true",
                        help="Close all triangulable short loops regardless of surrounding normals.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    root = MESHES / "local_tsdf_repair_20261130/scan83_region"
    base = MESHES / "ggs_baseline/scan83"
    before = root / "recon_post.ply"
    native = o3d.io.read_triangle_mesh(str(before))
    joined, candidates, accepted = close_residual(native, .002, args.all_small_loops)
    before_faces = len(native.triangles)
    old_edges, _ = boundary_with_owners(np.asarray(native.triangles))
    new_edges, _ = boundary_with_owners(joined)
    coords = np.asarray(native.vertices)
    length = lambda edge: float(np.linalg.norm(coords[edge[:,0]]-coords[edge[:,1]],axis=1).sum())
    native.triangles = o3d.utility.Vector3iVector(joined)
    output = args.out / "recon_post.ply"
    if not o3d.io.write_triangle_mesh(str(output), native):
        raise OSError(output)
    camera = next(c for c in json.loads((base/"cameras.json").read_text()) if c["img_name"]=="0000")
    paths = (base/"recon_post.ply", before, output)
    checks = dict([visibility(paths, camera, "face", np.s_[172:388,145:317], {}),
                   visibility(paths, camera, "full", np.s_[:,:], {"width":1100,"fov_scale":1.5})])
    results = {"all_small_loops": args.all_small_loops, "candidate_loops": candidates, "filled_loops": accepted,
               "added_triangles": len(joined)-before_faces, "boundary_before": length(old_edges),
               "boundary_after": length(new_edges), "views": checks}
    (args.out/"receipt.json").write_text(json.dumps(results,indent=2)+"\n")
    title = "区域回填＋全补可三角化小环" if args.all_small_loops else "区域回填＋邻面一致性补片"
    save_comparison(paths, camera, args.out/"comparison.png",
                    final_label=title, middle_label="区域八体素回填")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
