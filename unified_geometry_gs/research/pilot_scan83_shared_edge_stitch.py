"""Conservative shared-edge stitch of small scan83 nose-area loops."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

VOXEL = .002
TARGETS = {"upper": (263.2, 248.4), "left": (225.7, 281.9)}


# Boundary extraction and loop traversal follow the project's existing pilots.
def oriented_boundary(triangles):
    directed = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                               triangles[:, [2, 0]]])
    keys = np.sort(directed, axis=1).astype(np.uint64)
    keys = (keys[:, 0] << 32) | keys[:, 1]
    _, first, counts = np.unique(keys, return_index=True, return_counts=True)
    return directed[first[counts == 1]]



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



def cast(points, faces, camera, width):
    height = round(width * camera["height"] / camera["width"])
    y, x = np.mgrid[:height, :width]
    scale = width / camera["width"]
    local = np.stack([(x-width/2)/(camera["fx"]*scale),
                      (y-height/2)/(camera["fy"]*scale), np.ones_like(x)], axis=-1)
    rays = np.concatenate([np.broadcast_to(camera["position"], local.shape),
                           local @ np.asarray(camera["rotation"]).T], axis=-1)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(points.astype("float32")),
                        o3d.core.Tensor(faces.astype("uint32")))
    return scene.cast_rays(o3d.core.Tensor(rays.astype("float32")))["t_hit"].numpy()


def fan(points, loop):
    rim = points[loop]
    delta = rim - rim.mean(axis=0)
    _, _, basis = np.linalg.svd(delta, full_matrices=False)
    if np.max(np.abs(delta @ basis[2])) > .5 * VOXEL:
        return None
    xy = delta @ basis[:2].T
    step = np.roll(xy, -1, axis=0) - xy
    # All vertices must lie to the same side of every edge: a simple convex ring.
    rel = xy[None, :, :] - xy[:, None, :]
    cross = step[:, 0, None] * rel[:, :, 1] - step[:, 1, None] * rel[:, :, 0]
    if not (np.all(cross >= -1e-11) or np.all(cross <= 1e-11)):
        return None
    patch = np.column_stack([np.full(len(loop)-2,loop[0]), loop[1:-1], loop[2:]])
    a, b, c = points[patch].transpose(1,0,2)
    if np.any(np.linalg.norm(np.cross(b-a,c-a),axis=1) < 1e-9):
        return None
    if np.max(np.linalg.norm(points[patch]-np.roll(points[patch],1,axis=1),axis=2)) > 6 * VOXEL:
        return None
    return patch


def intersects(points, faces, patch):
    box = points[patch].reshape(-1,3)
    tri = points[faces]
    nearby = faces[((tri.max(axis=1) >= box.min(axis=0)-1e-7) &
                    (tri.min(axis=1) <= box.max(axis=0)+1e-7)).all(axis=1)]
    def undirected(triangles):
        return np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                                       triangles[:, [2, 0]]]), axis=1)
    edges, degree = np.unique(undirected(patch), axis=0, return_counts=True)
    existing = {tuple(e) for e in undirected(nearby)}
    if any(tuple(e) in existing for e in edges[degree > 1]):
        return True
    joined = np.concatenate([nearby,patch])
    ids, remap = np.unique(joined,return_inverse=True)
    local = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(points[ids]),
                                    o3d.utility.Vector3iVector(remap.reshape(-1,3)))
    pairs = np.asarray(local.get_self_intersecting_triangles())
    return bool(np.any(pairs >= len(nearby)))


def compare(before, after):
    finite = np.isfinite(before)
    common = finite & np.isfinite(after)
    return {
        "new_hits": int(np.count_nonzero(~finite & np.isfinite(after))),
        "lost_hits": int(np.count_nonzero(finite & ~np.isfinite(after))),
        "moved_more_than_quarter_voxel": int(np.count_nonzero(
            np.abs(before[common]-after[common]) > .25*VOXEL)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input","cameras","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    mesh=o3d.io.read_triangle_mesh(str(args.input))
    points, faces=np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    if not len(faces):
        raise ValueError("Input mesh has no triangles")
    cameras={c["img_name"]:c for c in json.loads(args.cameras.read_text())}
    camera=cameras["0000"]
    xyz=(points-camera["position"]) @ np.asarray(camera["rotation"])
    scale=950/camera["width"]
    with np.errstate(divide="ignore",invalid="ignore"):
        uv=xyz[:,:2]/xyz[:,2,None]*[camera["fx"]*scale,camera["fy"]*scale]+[475,round(camera["height"]*scale)/2]
    edges=oriented_boundary(faces)
    edge_set={tuple(e) for e in edges}
    checks=[("0000",950),("0000",1900),("0008",950),("0016",950)]
    before={k:cast(points,faces,cameras[k[0]],k[1]) for k in checks}
    loops=list(small_loops(points,edges,.012))
    joined=faces
    audit=[]
    for label, center in TARGETS.items():
        accepted=[]
        for loop in loops:
            if not np.all(np.abs(uv[loop]-center)<15) or np.ptp(xyz[loop,2]) > 3*VOXEL:
                continue
            patch=fan(points,loop)
            if patch is None:
                continue
            seam=oriented_boundary(patch)
            if len(seam)!=len(loop) or not all((b,a) in edge_set for a,b in seam):
                continue
            if intersects(points,joined,patch):
                continue
            candidate=np.concatenate([joined,patch])
            if len(oriented_boundary(joined))-len(oriented_boundary(candidate))!=len(loop):
                continue
            primary=compare(before[("0000",950)],cast(points,candidate,camera,950))
            if primary["lost_hits"] or primary["moved_more_than_quarter_voxel"]:
                continue
            accepted.append((primary["new_hits"],loop,patch))
        if not accepted:
            audit.append({"area":label,"status":"no admissible ring"})
            continue
        for _,loop,patch in sorted(accepted,key=lambda item:(-item[0],-len(item[1]),int(item[1].min()))):
            candidate=np.concatenate([joined,patch])
            views={f"{v}/{w}":compare(before[(v,w)],cast(points,candidate,cameras[v],w)) for v,w in checks}
            if not views["0000/1900"]["new_hits"] or any(
                result["lost_hits"] or result["moved_more_than_quarter_voxel"] for result in views.values()
            ):
                continue
            joined=candidate
            audit.append({"area":label,"status":"stitched","seam_edges":len(loop),
                          "faces_added":len(patch),"centroid_950":uv[loop].mean(axis=0).tolist(),
                          "centroid_distance_to_target_px":float(np.linalg.norm(uv[loop].mean(axis=0)-center)),
                          "ring_vertex_ids":loop.tolist()})
            break
        else:
            audit.append({"area":label,"status":"no candidate passed visibility checks"})
    args.out.mkdir(parents=True,exist_ok=False)
    if len(joined)>len(faces):
        mesh.triangles=o3d.utility.Vector3iVector(joined)
        mesh.compute_triangle_normals()
        if not o3d.io.write_triangle_mesh(str(args.out/"stitch_trial.ply"),mesh):
            raise OSError("Failed to save stitched mesh")
    report={
        "input":str(args.input),"input_sha256":hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "camera_sha256":hashlib.sha256(args.cameras.read_bytes()).hexdigest(),
        "open3d":o3d.__version__,"vertices_unchanged":len(points),
        "faces_before":len(faces),"faces_after":len(joined),
        "open_edges_before":len(edges),"open_edges_after":len(oriented_boundary(joined)),
        "views":{f"{v}/{w}":compare(before[(v,w)],cast(points,joined,cameras[v],w)) for v,w in checks},
        "rings":audit,
    }
    if len(joined)>len(faces):
        report["output_sha256"]=hashlib.sha256((args.out/"stitch_trial.ply").read_bytes()).hexdigest()
    (args.out/"receipt.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
