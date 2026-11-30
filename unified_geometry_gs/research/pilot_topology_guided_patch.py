"""Close small topological holes using a nearby baseline surface as a guide."""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from pilot_baseline_face_patch import MESHES, build_scene, save_comparison
from pilot_local_planar_patch import oriented_boundary


def small_loops(points, edges, h):
    ids, inverse = np.unique(edges, return_inverse=True)
    start, end = inverse.reshape(-1, 2).T
    shape = (len(ids), len(ids))
    count, labels = connected_components(
        coo_matrix((np.ones(len(start)), (start, end)), shape=shape), directed=False)
    balanced = (np.bincount(start, minlength=len(ids)) == 1) & (
        np.bincount(end, minlength=len(ids)) == 1)
    bad = np.bincount(labels, weights=~balanced, minlength=count)
    edge_lengths = np.linalg.norm(points[edges[:, 0]]-points[edges[:, 1]], axis=1)
    perimeter = np.bincount(labels[start], weights=edge_lengths, minlength=count)
    groups = np.flatnonzero((bad == 0) & (perimeter <= 20*h))
    successor = np.empty(len(ids), dtype=int)
    successor[start] = end
    order = np.argsort(labels, kind="stable")
    offsets = np.searchsorted(labels[order], np.arange(count + 1))
    for group in groups:
        first = order[offsets[group]]
        sequence = [first]
        while successor[sequence[-1]] != first:
            sequence.append(successor[sequence[-1]])
        if len(sequence) >= 3:
            yield ids[np.array(sequence[::-1])]


def closest(scene, points):
    result = scene.compute_closest_points(o3d.core.Tensor(np.asarray(points, dtype="float32")))
    return result["points"].numpy(), result["primitive_normals"].numpy()


def extend(mesh, points, faces, colors):
    vertices = np.concatenate([np.asarray(mesh.vertices), points], axis=0)
    triangles = np.concatenate([np.asarray(mesh.triangles), faces], axis=0)
    result = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),
                                      o3d.utility.Vector3iVector(triangles))
    result.vertex_colors = o3d.utility.Vector3dVector(
        np.concatenate([np.asarray(mesh.vertex_colors), colors], axis=0))
    result.compute_vertex_normals()
    if mesh.has_vertex_normals():
        np.asarray(result.vertex_normals)[:len(mesh.vertices)] = np.asarray(mesh.vertex_normals)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scan", type=int, default=83)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    scan = f"scan{args.scan}"
    donor, narrow = [MESHES / m / scan for m in ("ggs_baseline", "ggs_pipeline")]
    paths = [donor / "recon_post.ply", narrow / "recon_post.ply", narrow / "recon_aligned.ply"]
    donor_mesh, mesh, aligned = [o3d.io.read_triangle_mesh(str(path)) for path in paths]
    points, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    if not np.array_equal(faces, np.asarray(aligned.triangles)):
        raise ValueError("Evaluation mesh must have matching triangle indices")
    h = .002
    edges = oriented_boundary(faces)
    loops = list(small_loops(points, edges, h))
    centers = np.array([points[loop].mean(axis=0) for loop in loops])
    donor_scene = build_scene(donor_mesh)
    donor_centers, donor_normals = closest(donor_scene, centers)
    donor_boundary, _ = closest(donor_scene, np.concatenate([points[loop] for loop in loops]))
    counts = [len(loop) for loop in loops]
    boundary_support = np.split(donor_boundary, np.cumsum(counts)[:-1])
    colors, added_points, patch_faces = [], [], []
    for loop, center, dc, normal, support in zip(
            loops, centers, donor_centers, donor_normals, boundary_support):
        local = points[loop] - center
        if np.linalg.norm(dc-center) > 2*h or np.max(np.linalg.norm(
                support-points[loop], axis=1)) > 2*h:
            continue
        axis = np.cross(local, np.roll(local,-1,axis=0)).sum(axis=0)
        norm = np.linalg.norm(axis)
        if norm < 1e-5*h*h:
            continue
        axis /= norm
        if abs(axis @ normal) < .75 or np.abs(local @ axis).max() > .7*h:
            continue
        proposed = center + np.clip((dc-center) @ axis, -.75*h, .75*h)*axis
        radial = points[loop]-proposed
        areas = np.cross(radial,np.roll(radial,-1,axis=0)) @ axis
        if np.min(areas) <= 1e-5*h*h:
            continue
        index = len(points) + len(added_points)
        patch_faces.append(np.column_stack([loop, np.roll(loop,-1), np.full(len(loop),index)]))
        added_points.append(proposed)
        colors.append(np.asarray(mesh.vertex_colors)[loop].mean(axis=0))
    if not patch_faces:
        raise ValueError("No loops passed donor support")
    patches = np.concatenate(patch_faces)
    vertices = np.asarray(added_points)
    native = extend(mesh, vertices, patches, colors)
    design = np.column_stack([points[::73],np.ones(len(points[::73]))])
    target = np.asarray(aligned.vertices)[::73]
    transform = np.linalg.lstsq(design,target,rcond=None)[0]
    if np.max(np.linalg.norm(design @ transform - target,axis=1)) > .001:
        raise ValueError("Invalid alignment correspondence")
    aligned_patch = extend(aligned, np.column_stack([vertices,np.ones(len(vertices))]) @ transform,
                           patches, colors)
    for output,name in [(native,"patched_native.ply"),(aligned_patch,"patched_aligned.ply")]:
        if not o3d.io.write_triangle_mesh(str(args.out/name),output):
            raise OSError(name)
    delta_edges = oriented_boundary(np.asarray(native.triangles))
    length = lambda e: float(np.linalg.norm(points[e[:,0]] - points[e[:,1]],axis=1).sum())
    receipt = {"scan": args.scan, "loops_screened": len(loops), "loops_closed":len(patch_faces),
               "original_faces":len(faces), "patch_faces":len(patches),
               "boundary_edges_before":len(edges), "boundary_edges_after":len(delta_edges),
               "boundary_length_before":length(edges), "boundary_length_after":length(delta_edges)}
    (args.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    camera = next(c for c in json.loads((narrow/"cameras.json").read_text()) if c["img_name"]=="0000")
    save_comparison((*paths[:2],args.out/"patched_native.ply"),camera,args.out/"comparison.png", final_label="拓扑引导补片")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
