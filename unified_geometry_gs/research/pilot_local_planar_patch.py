"""Fixed-geometry pilot for conservatively filling short planar mesh boundaries."""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def oriented_boundary(triangles):
    directed = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                               triangles[:, [2, 0]]])
    keys = np.sort(directed, axis=1).astype(np.uint64)
    keys = (keys[:, 0] << 32) | keys[:, 1]
    _, first, counts = np.unique(keys, return_index=True, return_counts=True)
    return directed[first[counts == 1]]


def proposed_triangles(vertices, edges, voxel):
    nodes, inverse = np.unique(edges, return_inverse=True)
    start, end = inverse.reshape(-1, 2).T
    shape = (len(nodes), len(nodes))
    count, labels = connected_components(
        coo_matrix((np.ones(len(start)), (start, end)), shape=shape), directed=False)
    perimeter = np.bincount(labels[start], weights=np.linalg.norm(
        vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1), minlength=count)
    indegree = np.bincount(end, minlength=len(nodes))
    outdegree = np.bincount(start, minlength=len(nodes))
    irregular = np.bincount(labels, weights=(indegree != 1) | (outdegree != 1), minlength=count)
    groups = np.flatnonzero((perimeter >= 4 * voxel) & (perimeter <= 12 * voxel) & (irregular == 0))
    successor = np.empty(len(nodes), dtype=int)
    successor[start] = end
    order = np.argsort(labels, kind="stable")
    splits = np.searchsorted(labels[order], np.arange(count + 1))
    patches = []
    for group in groups:
        first = order[splits[group]]
        loop = [first]
        while successor[loop[-1]] != first:
            loop.append(successor[loop[-1]])
        ids = nodes[np.array(loop[::-1])]
        points = vertices[ids]
        centered = points - points.mean(axis=0)
        _, _, basis = np.linalg.svd(centered, full_matrices=False)
        if np.abs(centered @ basis[2]).max() > .35 * voxel:
            continue
        xy = centered @ basis[:2].T
        steps = np.roll(xy, -1, axis=0) - xy
        next_steps = np.roll(steps, -1, axis=0)
        turns = steps[:, 0] * next_steps[:, 1] - steps[:, 1] * next_steps[:, 0]
        if not ((turns > 1e-5 * voxel**2).all() or (turns < -1e-5 * voxel**2).all()):
            continue
        if np.linalg.norm(points[:, None] - points[None, :], axis=2).max() > 4 * voxel:
            continue
        patches.append(np.column_stack([np.repeat(ids[0], len(ids) - 2), ids[1:-1], ids[2:]]))
    return patches, len(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--aligned", type=Path, help="Optional copy in DTU evaluation coordinates")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voxel", type=float, default=.002)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    mesh = o3d.io.read_triangle_mesh(str(args.input))
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    outputs = [(mesh, "patched_native.ply")]
    if args.aligned is not None:
        aligned = o3d.io.read_triangle_mesh(str(args.aligned))
        if not np.array_equal(faces, np.asarray(aligned.triangles)):
            raise ValueError("Native and aligned triangle indices must match")
        outputs.append((aligned, "patched_aligned.ply"))
    edges = oriented_boundary(faces)
    patches, candidate_count = proposed_triangles(vertices, edges, args.voxel)
    joined = np.concatenate([faces, *patches])
    before_edges = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1).sum()
    after = oriented_boundary(joined)
    after_edges = np.linalg.norm(vertices[after[:, 0]] - vertices[after[:, 1]], axis=1).sum()
    for obj, name in outputs:
        obj.triangles = o3d.utility.Vector3iVector(joined)
        if not o3d.io.write_triangle_mesh(str(args.out / name), obj):
            raise OSError(f"Could not write {name}")
    results = {"input": str(args.input), "alignment": str(args.aligned),
               "voxel": args.voxel, "size_candidates": candidate_count,
               "patched_loops": len(patches), "triangles_added": len(joined) - len(faces),
               "open_boundary_length_before": float(before_edges),
               "open_boundary_length_after": float(after_edges)}
    (args.out / "patch_receipt.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
