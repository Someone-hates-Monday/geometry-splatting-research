"""Fit complete boundary patches with same-model TSDF meshes as geometric guides."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d

from pilot_baseline_face_patch import MESHES, build_scene
from pilot_clipped_seam_patch import candidates, triangulate_loop, zipper_candidates
from pilot_local_planar_patch import oriented_boundary
from pilot_topology_guided_patch import closest, extend, small_loops


VOXEL = .002
FACE_BOX = (.15263, .24225, .33369, .54648)
PROFILES = {
    "strict": {"span": 6, "perimeter": 450, "q95": 2, "peak": 4},
    "relaxed": {"span": 14, "perimeter": 650, "q95": 4, "peak": 8},
}


def read_mesh(path):
    mesh = o3d.io.read_triangle_mesh(str(path))
    if not len(mesh.triangles):
        raise ValueError(f"Empty mesh: {path}")
    return mesh


def inside_face(points, camera):
    camera_points = (points - camera["position"]) @ np.asarray(camera["rotation"])
    x, y, z = camera_points.T
    if np.any(z <= 0):
        return False
    u = np.median(x / z) * camera["fx"] / camera["width"] + .5
    v = np.median(y / z) * camera["fy"] / camera["height"] + .5
    x0, y0, x1, y1 = FACE_BOX
    return x0 < u < x1 and y0 < v < y1


def local_collision(points, source, patch):
    combined = np.concatenate([source, patch])
    ids, index = np.unique(combined, return_inverse=True)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(points[ids]),
                                    o3d.utility.Vector3iVector(index.reshape(-1, 3)))
    intersections = np.asarray(mesh.get_self_intersecting_triangles())
    return bool(intersections.size and np.any(intersections >= len(source)))


def patch_proposals(boundary, camera, span):
    for name, xy in candidates(boundary, [camera]):
        triangles = triangulate_loop(xy)
        if triangles is not None:
            yield name, triangles
    for triangles in zipper_candidates(boundary, span):
        yield "paired boundary arcs", triangles


def fit_block(points, loop, donor_scenes, camera, options, existing_faces):
    boundary = points[loop]
    span = options["span"] * VOXEL
    desired = np.column_stack([np.arange(len(loop)), np.roll(np.arange(len(loop)), -1)])
    proposals = []
    for name, triangles in patch_proposals(boundary, camera, span):
        if len(triangles) != len(loop) - 2:
            continue
        seam = oriented_boundary(triangles)
        order = np.argsort(seam[:, 0])
        if not np.array_equal(seam[order], desired):
            continue
        corners = boundary[triangles]
        segments = corners - np.roll(corners, 1, axis=1)
        if np.max(np.linalg.norm(segments, axis=2)) > span:
            continue
        area = np.linalg.norm(np.cross(segments[:, 1], segments[:, 2]), axis=1)
        if np.any(area <= 1e-6 * VOXEL**2):
            continue
        centers = corners.mean(axis=1)
        midpoints = ((corners + np.roll(corners, 1, axis=1)) * .5).reshape(-1, 3)
        proposals.append((name, triangles, centers, midpoints, area))

    if not proposals:
        return None, "no complete patch within span and seam constraints"
    low, high = boundary.min(axis=0)-VOXEL, boundary.max(axis=0)+VOXEL
    triangles = points[existing_faces]
    nearby = existing_faces[((triangles.max(axis=1) >= low) &
                             (triangles.min(axis=1) <= high)).all(axis=1)]
    for band, donor in donor_scenes:
        results = []
        for name, local_faces, centers, midpoints, area in proposals:
            samples = np.concatenate([centers, midpoints])
            donor_points, _ = closest(donor, samples)
            distances = np.linalg.norm(donor_points - samples, axis=1) / VOXEL
            q95 = float(np.quantile(distances, .95))
            if q95 > options["q95"] or distances.max() > options["peak"]:
                continue
            patch = loop[local_faces]
            # Reject an interior diagonal already present in the parent mesh.
            directed = np.concatenate([patch[:, [0, 1]], patch[:, [1, 2]], patch[:, [2, 0]]])
            undirected, degree = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
            existing_edges = {tuple(edge) for edge in np.sort(np.concatenate(
                [nearby[:, [0, 1]], nearby[:, [1, 2]], nearby[:, [2, 0]]]), axis=1)}
            if any(tuple(edge) in existing_edges for edge in undirected[degree > 1]):
                continue
            if local_collision(points, nearby, patch):
                continue
            score = float(np.average(distances[:len(centers)], weights=area))
            results.append((score, name, patch, q95, float(area.sum()*.5)))
        if results:
            _, name, patch, q95, surface_area = min(results, key=lambda item: item[0])
            return (band, name, patch, q95, surface_area), None
    return None, "donor support or collision check failed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donors", type=Path, required=True)
    parser.add_argument("--input", type=Path, help="Parent mesh; defaults to the four-voxel control.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    args = parser.parse_args()
    input_path = args.input or args.donors / "recon_before_repair.ply"
    mesh = read_mesh(input_path)
    points, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    donor_scenes = [(band, build_scene(read_mesh(args.donors / name))) for band, name in
                    ((8, "local_donor_8.ply"), (12, "local_donor_fallback.ply"))]
    camera_path = MESHES / "ggs_pipeline" / "scan83" / "cameras.json"
    camera = next(c for c in json.loads(camera_path.read_text()) if c["img_name"] == "0000")
    options = PROFILES[args.profile]
    start = perf_counter()
    boundary_edges = oriented_boundary(faces)
    loops = [loop for loop in small_loops(points, boundary_edges, options["perimeter"]*VOXEL/20)
             if inside_face(points[loop], camera)]
    patches, audit = [], []
    joined = faces
    for loop in sorted(loops, key=lambda item: (len(item), int(item.min()))):
        record = {"first_vertex": int(loop.min()), "seam_edges": len(loop)}
        if len(loop) > 350:
            audit.append(dict(record, rejected="more than 350 boundary vertices"))
            continue
        result, reason = fit_block(points, loop, donor_scenes, camera, options, joined)
        if result is None:
            audit.append(dict(record, rejected=reason))
            continue
        band, method, patch, q95, area = result
        joined = np.concatenate([joined, patch])
        patches.append(patch)
        audit.append(dict(record, donor_band=band, method=method, donor_distance_q95_voxels=q95,
                          patch_area=area))
    after_edges = oriented_boundary(joined)
    expected_removed = sum(row["seam_edges"] for row in audit if "donor_band" in row)
    if len(boundary_edges) - len(after_edges) != expected_removed:
        raise RuntimeError("Patch seam verification failed")
    repaired = extend(mesh, np.empty((0, 3)), np.concatenate(patches) if patches else
                      np.empty((0, 3), dtype=int), np.empty((0, 3)))
    args.out.mkdir(parents=True, exist_ok=False)
    if not o3d.io.write_triangle_mesh(str(args.out / "recon_post.ply"), repaired):
        raise OSError("Failed to save patched mesh")
    stats = {"profile": args.profile, "input": str(input_path), "limits_voxels": options,
             "candidate_loops": len(loops),
             "closed_by_8": sum(row.get("donor_band") == 8 for row in audit),
             "closed_by_12": sum(row.get("donor_band") == 12 for row in audit),
             "open_edges_before": len(boundary_edges), "open_edges_after": len(after_edges),
             "triangles_added": len(joined)-len(faces), "seconds": perf_counter()-start,
             "loops": audit}
    (args.out / "receipt.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({key: value for key, value in stats.items() if key != "loops"}))


if __name__ == "__main__":
    main()
