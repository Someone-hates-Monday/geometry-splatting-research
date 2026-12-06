"""Extend the rear surface at two specified scan83 nose gaps along existing mesh edges."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from pilot_scan83_shared_edge_stitch import TARGETS, VOXEL, cast, compare, oriented_boundary, small_loops


def model_camera(camera):
    rotation = np.asarray(camera["rotation"])
    origin = np.asarray(camera["position"])
    scale = 950 / camera["width"]
    focal = np.array([camera["fx"], camera["fy"]]) * scale
    principal = np.array([475, round(950 * camera["height"] / camera["width"]) / 2])
    return rotation, origin, focal, principal


def scene(points, faces):
    result = o3d.t.geometry.RaycastingScene()
    result.add_triangles(o3d.core.Tensor(points.astype(np.float32)),
                         o3d.core.Tensor(faces.astype(np.uint32)))
    return result


def roi_rays(camera, center, radius, width):
    scale = width / 950
    focal = np.array([camera["fx"], camera["fy"]]) * width / camera["width"]
    principal = [width / 2, round(width * camera["height"] / camera["width"]) / 2]
    low, high = np.floor((center-radius)*scale).astype(int), np.ceil((center+radius)*scale).astype(int)
    yy, xx = np.mgrid[low[1]:high[1]+1, low[0]:high[0]+1]
    xy = np.stack([xx, yy], axis=-1)
    direction = np.concatenate([(xy-principal)/focal,np.ones((*xx.shape,1))],axis=-1)
    origins = np.broadcast_to(camera["position"],direction.shape)
    rays = np.concatenate([origins,direction @ np.asarray(camera["rotation"]).T],axis=-1)
    return o3d.core.Tensor(rays.astype(np.float32)), xy, np.linalg.norm(xy-center*scale,axis=-1) < radius*scale


def hit(tree, rays):
    return tree.cast_rays(rays)["t_hit"].numpy()


def closest_edge(uv, ring, target, depth):
    starts = uv[ring]
    step = np.roll(starts,-1,axis=0)-starts
    length_sq = np.sum(step*step,axis=1)
    t = np.clip(np.sum((target-starts)*step,axis=1)/np.maximum(length_sq,1e-10),0,1)
    projection = starts+t[:,None]*step
    distance = np.linalg.norm(target-projection,axis=1)
    valid = (depth[ring]>2.475)&(depth[np.roll(ring,-1)]>2.475)&(length_sq>1e-10)
    return np.argsort(np.where(valid,distance,np.inf)), projection, distance, valid


def strip(arc, new_indices):
    triangles = []
    for a,b,c,d in zip(arc[:-1],arc[1:],new_indices[:-1],new_indices[1:]):
        if b != d:
            triangles.append([a,b,d])
        if a != c:
            triangles.append([a,d,c])
    return np.asarray(triangles)


def collision(points, existing, added):
    region = points[added].reshape(-1,3)
    triangles = points[existing]
    near = existing[((triangles.max(1)>=region.min(0)-1e-7)&
                     (triangles.min(1)<=region.max(0)+1e-7)).all(1)]
    # A dangling strip must still share its rim in the collision mesh.
    used, remap = np.unique(np.concatenate([near,added]),return_inverse=True)
    local = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(points[used]),
                                     o3d.utility.Vector3iVector(remap.reshape(-1,3)))
    return bool(np.any(np.asarray(local.get_self_intersecting_triangles())>=len(near)))


def candidates(points, uv, depth, ring, center, camera):
    order, projections, distance, valid = closest_edge(uv,ring,center,depth)
    rotation, origin, focal, principal = model_camera(camera)
    for idx in order[:8]:
        if not valid[idx] or not .1 < distance[idx] < 9:
            continue
        push = center-projections[idx]
        for radius in (5,8,12,17):
            arc = ring[np.arange(idx-radius,idx+radius+2)%len(ring)]
            rim = uv[arc]
            if np.min(depth[arc])<2.475 or np.ptp(depth[arc])>7*VOXEL:
                continue
            accumulate = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(rim,axis=0),axis=1))]
            if accumulate[-1]<1:
                continue
            progress = accumulate/accumulate[-1]
            taper = np.minimum(np.minimum(progress,1-progress)*4,1)
            if taper[radius]<.7 or taper[radius+1]<.7:
                continue
            lo,hi = rim.min(0)-2,rim.max(0)+2
            source = np.flatnonzero(((uv>=lo)&(uv<=hi)).all(axis=1)&
                                    (np.abs(depth-np.median(depth[arc]))<5*VOXEL)&(depth>2.475))
            if len(source)<12:
                continue
            fit_source = np.column_stack([uv[source]-center,np.ones(len(source))])
            fit = np.linalg.lstsq(fit_source,1/depth[source],rcond=None)[0]
            errors = np.abs(1/(fit_source@fit)-depth[source])
            if np.quantile(errors,.80)>2.5*VOXEL:
                continue
            for factor in (1.15,1.4,1.65):
                out_xy = rim+taper[:,None]*push*factor
                # Carry each actual rim point's offset from the fitted plane.
                z0 = 1 / (np.column_stack([rim-center,np.ones(len(rim))]) @ fit)
                z1 = 1 / (np.column_stack([out_xy-center,np.ones(len(rim))]) @ fit)
                z = depth[arc]+(z1-z0)
                if not np.isfinite(z).all() or np.max(np.abs(z-depth[arc]))>5*VOXEL:
                    continue
                world = origin+(np.column_stack([(out_xy-principal)/focal,np.ones(len(rim))])
                                @rotation.T)*z[:,None]
                new_points = np.concatenate([points,world[1:-1]])
                new_ids = np.r_[arc[0],np.arange(len(points),len(new_points)),arc[-1]]
                added = strip(arc,new_ids)
                tri = new_points[added]
                cross = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
                if np.any(np.linalg.norm(cross,axis=1)<1e-9):
                    continue
                if np.max(np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2))>12*VOXEL:
                    continue
                yield new_points, added, arc, float(distance[idx])


def optimize(mesh, cameras):
    camera = cameras["0000"]
    old_points, old_faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    rotation, origin, focal, principal = model_camera(camera)
    xyz = (old_points-origin) @ rotation
    with np.errstate(divide="ignore",invalid="ignore"):
        uv = xyz[:,:2]/xyz[:,2,None]*focal+principal
    boundary = oriented_boundary(old_faces)
    loops = list(small_loops(old_points,boundary,.12))
    ring = next(ring for ring in loops if len(ring)==500 and ring.min()==1654)
    points, faces = old_points, old_faces
    records = []
    accepted_arcs = []
    for name, location in TARGETS.items():
        center = np.asarray(location)
        radius = 4 if name=="upper" else 6
        rays, xy, mask = roi_rays(camera,center,radius,2850)
        center_index = np.unravel_index(np.argmin(np.sum((xy-center*3)**2,axis=-1)),mask.shape)
        before = hit(scene(points,faces),rays)
        choices = []
        for new_points, added, arc, distance in candidates(points,uv,xyz[:,2],ring,center,camera):
            # Score on the exact target rays before running the full mesh collision check.
            filled = hit(scene(new_points,added),rays)
            if not np.isfinite(filled[center_index]) or np.isfinite(before[center_index]):
                continue
            after = np.minimum(before,filled)
            score = compare(before[mask],after[mask])
            if score["moved_more_than_quarter_voxel"] or not score["new_hits"]:
                continue
            choices.append((score["new_hits"],len(added),distance,new_points,added,arc,score))
        side_depths = {view:cast(points,faces,cameras[view],950) for view in ("0008","0016")}
        for _,_,distance,new_points,added,arc,score in sorted(choices,key=lambda c:(-c[0],c[1],c[2])):
            if any(compare(depth,np.minimum(depth,cast(new_points,added,cameras[view],950)))
                   ["moved_more_than_quarter_voxel"] for view,depth in side_depths.items()):
                continue
            if collision(new_points,faces,added):
                continue
            new_faces = np.concatenate([faces,added])
            old_edges = {tuple(e) for e in oriented_boundary(faces)}
            new_edges = {tuple(e) for e in oriented_boundary(new_faces)}
            seam = set(zip(arc[1:],arc[:-1]))
            if not seam.issubset(old_edges-new_edges) or len(old_edges-new_edges)!=len(seam):
                continue
            points,faces = new_points,new_faces
            records.append({"target":name,"status":"connected_extension","shared_rim_edges":len(seam),
                            "new_open_edges":len(new_edges-old_edges),"new_faces":len(added),
                            "target_to_old_rim_950_px":distance,"target_roi_2850":score,
                            "center_depth_after_2850": float(min(before[center_index],
                                hit(scene(new_points,added),rays)[center_index])),
                            "rim_vertex_ids":arc.tolist()})
            accepted_arcs.append(arc)
            break
        else:
            records.append({"target":name,"status":"rejected","shortlisted":len(choices)})
    return points, faces, records, accepted_arcs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input","cameras","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    mesh = o3d.io.read_triangle_mesh(str(args.input))
    cameras = {c["img_name"]:c for c in json.loads(args.cameras.read_text())}
    points,faces,records,arcs = optimize(mesh,cameras)
    original_points,original_faces = np.asarray(mesh.vertices),np.asarray(mesh.triangles)
    args.out.mkdir(parents=True,exist_ok=False)
    colors = np.asarray(mesh.vertex_colors)
    if arcs:
        output = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(points),o3d.utility.Vector3iVector(faces))
        if mesh.has_vertex_colors():
            output.vertex_colors = o3d.utility.Vector3dVector(np.concatenate(
                [colors]+[colors[arc[1:-1]] for arc in arcs]))
        output.compute_vertex_normals()
        if mesh.has_vertex_normals():
            untouched = np.ones(len(original_points),dtype=bool)
            untouched[np.concatenate(arcs)] = False
            np.asarray(output.vertex_normals)[:len(original_points)][untouched] = np.asarray(mesh.vertex_normals)[untouched]
        name=args.out/"connected_rim.ply"
        if not o3d.io.write_triangle_mesh(str(name),output):
            raise OSError(name)
        saved=o3d.io.read_triangle_mesh(str(name))
        assert np.array_equal(np.asarray(saved.vertices)[:len(original_points)],original_points)
        assert np.array_equal(np.asarray(saved.triangles),faces)
        new_edges = {tuple(edge) for edge in oriented_boundary(np.asarray(saved.triangles))}
        for arc in arcs:
            assert all((b,a) not in new_edges and (a,b) not in new_edges for a,b in zip(arc[:-1],arc[1:]))
        delta = {
            "original_vertex_count":len(original_points), "original_face_count":len(original_faces),
            "vertices_appended":points[len(original_points):].tolist(),
            "vertex_color_source_ids":np.concatenate([arc[1:-1] for arc in arcs]).tolist(),
            "faces_appended":faces[len(original_faces):].tolist(),
        }
        (args.out/"mesh_delta.json").write_text(json.dumps(delta,indent=2)+"\n")
    views = {}
    for view,width in [("0000",950),("0000",2375),("0000",3325),("0008",950),("0016",950)]:
        views[f"{view}/{width}"] = compare(cast(original_points,original_faces,cameras[view],width),
                                          cast(points,faces,cameras[view],width))
    receipt = {"input":str(args.input),"input_sha256":hashlib.sha256(args.input.read_bytes()).hexdigest(),
               "open3d":o3d.__version__,
               "camera_sha256":hashlib.sha256(args.cameras.read_bytes()).hexdigest(),
               "vertex_count":[len(original_points),len(points)],"face_count":[len(original_faces),len(faces)],
               "open_edges":[len(oriented_boundary(original_faces)),len(oriented_boundary(faces))],
               "targets":records,"full_view_checks":views}
    if arcs:
        receipt["output_sha256"]=hashlib.sha256(name.read_bytes()).hexdigest()
    (args.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    main()
