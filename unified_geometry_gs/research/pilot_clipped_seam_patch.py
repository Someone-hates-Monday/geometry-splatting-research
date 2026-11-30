"""Target long scan83 cracks with clipped, seam-sharing donor-guided patches."""
import argparse
import json
from pathlib import Path

import mapbox_earcut
import numpy as np
import open3d as o3d

from pilot_baseline_face_patch import MESHES, build_scene, cast, rays_for_view, save_comparison
from pilot_local_planar_patch import oriented_boundary
from pilot_topology_guided_patch import closest, extend, small_loops


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def triangulate_loop(xy):
    """Reject loops with projected crossings and require the exact input seam."""
    start, end = xy, np.roll(xy, -1, axis=0)
    direction = end - start
    side_a = cross2(direction[:, None], start[None, :] - start[:, None])
    side_b = cross2(direction[:, None], end[None, :] - start[:, None])
    crossing = (side_a * side_b < -1e-22) & (side_a.T * side_b.T < -1e-22)
    if crossing.any():
        return None
    triangles = mapbox_earcut.triangulate_float64(
        np.ascontiguousarray(xy), np.array([len(xy)], dtype=np.uint32)).reshape(-1, 3)
    if len(triangles) != len(xy) - 2:
        return None
    seam = oriented_boundary(triangles)
    forward = (seam[:, 1] - seam[:, 0]) % len(xy)
    if len(seam) != len(xy):
        return None
    if np.all(forward == len(xy) - 1):
        triangles = triangles[:, [0, 2, 1]]
        seam = oriented_boundary(triangles)
        forward = (seam[:, 1] - seam[:, 0]) % len(xy)
    return triangles if np.all(forward == 1) else None


def candidates(points, views):
    centered = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    yield "local PCA", centered @ axes[:2].T
    for view in views:
        camera_points = (points - view["position"]) @ np.array(view["rotation"])
        if (camera_points[:, 2] > 0).all():
            yield view["img_name"], camera_points[:, :2] / camera_points[:, 2:]


def zipper_candidates(boundary, bridge_limit):
    """Search monotone pairings between opposite arcs under a local width cap."""
    n = len(boundary)
    distances = np.linalg.norm(boundary[:, None] - boundary[None, :], axis=2)
    start_points = set(np.linspace(0, n - 1, min(18, n), dtype=int))
    _, _, axes = np.linalg.svd(boundary-boundary.mean(axis=0), full_matrices=False)
    for axis in axes:
        start_points.update((int(np.argmin(boundary @ axis)), int(np.argmax(boundary @ axis))))
    poles = {tuple(sorted((a, int(np.argmax(distances[a]))))) for a in start_points}
    for start, end in sorted(poles):
        first = np.arange(start, end+1)
        second = np.r_[np.arange(start, -1, -1), np.arange(n-1, end-1, -1)]
        if min(len(first),len(second)) < 3:
            continue
        widths = distances[np.ix_(first,second)]
        cost = np.full(widths.shape,np.inf)
        step = np.zeros(widths.shape,dtype=np.int8)
        cost[1,1] = widths[1,1]**2
        for i,j in np.argwhere(widths[1:-1,1:-1]<=bridge_limit)+1:
            if i==j==1:
                continue
            up,left = cost[i-1,j],cost[i,j-1]
            if min(up,left) < np.inf:
                step[i,j] = 1 if up<=left else 2
                cost[i,j] = min(up,left)+widths[i,j]**2
        i,j=len(first)-2,len(second)-2
        if not np.isfinite(cost[i,j]) or widths[1,1]>bridge_limit:
            continue
        result = [[first[i],first[-1],second[j]]]
        while (i,j)!=(1,1):
            if step[i,j]==1:
                result.append([first[i-1],first[i],second[j]])
                i-=1
            else:
                result.append([first[i],second[j],second[j-1]])
                j-=1
        result.append([first[0],first[1],second[1]])
        yield np.asarray(result)


def fit_patch(points, loop, donor_scene, views, h, bridge_limit):
    boundary = points[loop]
    matches, _ = closest(donor_scene, boundary)
    if np.max(np.linalg.norm(matches - boundary, axis=1)) > 4*h:
        return None, "boundary too far from donor"
    best = None
    projections = [(label, triangulate_loop(xy)) for label,xy in candidates(boundary, views)]
    proposals = projections + [("3D paired arcs",triangles) for triangles in zipper_candidates(boundary,bridge_limit)]
    for label, local_triangles in proposals:
        if local_triangles is None:
            continue
        probe = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(boundary),
                                         o3d.utility.Vector3iVector(local_triangles))
        if probe.is_self_intersecting():
            continue
        triangle_points = boundary[local_triangles]
        centers = triangle_points.mean(axis=1)
        guide, normals = closest(donor_scene, centers)
        deltas = np.linalg.norm(guide - centers, axis=1)
        guide_inside = np.linalg.norm(guide - centers, axis=1) <= 2*h
        if np.quantile(deltas, .95) > 2*h or deltas.max() > 4*h:
            continue
        # Move the center only in the donor's normal direction. This keeps the seam fixed.
        shifts = np.sum((guide-centers)*normals, axis=1).clip(-.75*h, .75*h)
        center_ids = np.arange(len(boundary), len(boundary)+len(centers))
        refined = np.concatenate([np.column_stack([local_triangles[:, pair], center_ids])
                                  for pair in ((0,1),(1,2),(2,0))])
        support_shift = (shifts * guide_inside)[:, None] * normals
        for strength in (1.0, .25, 0.0):
            adjusted = centers + strength*support_shift
            probe = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(
                np.concatenate((boundary,adjusted))),o3d.utility.Vector3iVector(refined))
            if not probe.is_self_intersecting():
                break
        else:
            continue
        area = np.linalg.norm(np.cross(triangle_points[:, 1]-triangle_points[:, 0],
                                       triangle_points[:, 2]-triangle_points[:, 0]), axis=1)
        score = float(np.average(deltas, weights=area))
        if best is None or score < best[0]:
            best = score, loop[local_triangles], adjusted, label
    return (best, None) if best is not None else (None, "no donor-supported projection or short 3D bridge")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument('--bridge-voxels',type=float,default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    donor, narrow = [MESHES / mode / "scan83" for mode in ("ggs_baseline", "ggs_pipeline")]
    paths = [donor/"recon_post.ply", narrow/"recon_post.ply", narrow/"recon_aligned.ply"]
    baseline, mesh, aligned = [o3d.io.read_triangle_mesh(str(p)) for p in paths]
    points, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    if not np.array_equal(faces, np.asarray(aligned.triangles)):
        raise ValueError("Matched evaluation mesh required")
    views = {c["img_name"]: c for c in json.loads((narrow/"cameras.json").read_text())}
    scenes = [build_scene(m) for m in (baseline, mesh)]
    h = .002
    selected = {1654, 37252, 202286, 209634}
    loops = [loop for loop in small_loops(points, oriented_boundary(faces), .05)
             if int(loop.min()) in selected]
    if {int(loop.min()) for loop in loops} != selected:
        raise ValueError("The scan83 archive no longer matches the diagnosed boundary loops")
    additions, colors, triangles, audit = [], [], [], []
    offset = len(points)
    for loop in loops:
        result, reason = fit_patch(points, loop, scenes[0], list(views.values())[::2], h, args.bridge_voxels*h)
        if result is None:
            audit.append({"first_vertex": int(loop.min()), "rejected": reason})
            continue
        score, base_faces, centers, label = result
        centers_idx = np.arange(offset, offset + len(centers))
        offset += len(centers)
        additions.append(centers)
        colors.append(np.asarray(mesh.vertex_colors)[base_faces].mean(axis=1))
        for pair in ((0, 1), (1, 2), (2, 0)):
            triangles.append(np.column_stack([base_faces[:, pair], centers_idx]))
        audit.append({"first_vertex": int(loop.min()), "projection": label,
                      "weighted_donor_offset": score, "seam_edges": len(loop)})

    if not additions:
        (args.out/"receipt.json").write_text(json.dumps({"loops": audit},indent=2))
        return
    centers = np.concatenate(additions)
    colors = np.concatenate(colors)
    patch = np.concatenate(triangles)
    native = extend(mesh, centers, patch, colors)
    design = np.column_stack([points[::73], np.ones(len(points[::73]))])
    transform = np.linalg.lstsq(design, np.asarray(aligned.vertices)[::73], rcond=None)[0]
    if np.max(np.linalg.norm(design @ transform-np.asarray(aligned.vertices)[::73], axis=1))>.001:
        raise ValueError("Evaluation alignment mismatch")
    target = extend(aligned, np.column_stack([centers, np.ones(len(centers))]) @ transform, patch, colors)
    native_path, eval_path = args.out/"patched_native.ply", args.out/"patched_aligned.ply"
    for obj, name in [(native, native_path), (target, eval_path)]:
        if not o3d.io.write_triangle_mesh(str(name), obj):
            raise OSError(name)
    main_seams = oriented_boundary(faces)
    final_seams = oriented_boundary(np.asarray(native.triangles))
    rays = rays_for_view(views["0000"])
    hit_base, hit_narrow, hit_patch = [np.isfinite(cast(scene,rays)[0])
                                       for scene in (*scenes, build_scene(native))]
    region = np.s_[172:388,145:317]
    eligible = (hit_base & ~hit_narrow)[region]
    data = {"loops": audit, "added_triangles":len(patch),
            "bridge_limit_voxels":args.bridge_voxels, "boundary_edge_reduction":len(main_seams)-len(final_seams),
            "face_eligible":int(eligible.sum()), "face_recovered":int((eligible & hit_patch[region]).sum())}
    (args.out/"receipt.json").write_text(json.dumps(data,indent=2)+"\n")
    save_comparison((*paths[:2],native_path),views["0000"],args.out/"comparison.png",
                    final_label="沿原边裁剪并缝合")
    print(json.dumps(data))


if __name__ == "__main__":
    main()
