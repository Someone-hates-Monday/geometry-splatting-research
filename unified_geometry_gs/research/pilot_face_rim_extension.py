"""Test continuity-guided extensions from existing surface around tiny scan83 gaps."""
import argparse
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, find_objects, label

from pilot_baseline_face_patch import MESHES, build_scene, cast, rays_for_view, render, save_comparison


def supported_plane(design, depths, tolerance, dominant_rim):
    fitted = np.linalg.lstsq(design, 1/depths, rcond=None)[0]
    field = design @ fitted
    if np.all(field > 0) and np.max(np.abs(depths - 1/field)) <= tolerance:
        return fitted, np.ones(len(depths), dtype=bool)
    if not dominant_rim:
        return None, None
    left, top = design[:,0] < 0, design[:,1] < 0
    best = None
    sample = np.unique(np.linspace(0, len(depths)-1, min(24,len(depths)), dtype=int))
    for indices in combinations(sample,3):
        idx = np.array(indices)
        local = design[idx]
        if abs(np.linalg.det(local)) < 1e-9:
            continue
        fit = np.linalg.solve(local,1/depths[idx])
        value = design @ fit
        if (value <= 0).any():
            continue
        residual = np.abs(depths-1/value)
        good = residual <= tolerance
        support = int(good.sum())
        if support < .60*len(depths) or not all((good&side).sum()>=2 for side in
                                               (left,~left,top,~top)):
            continue
        score = support, -float(residual[good].mean())
        if best is None or score > best[0]:
            best = score, good
    if best is None:
        return None, None
    good = best[1]
    fit = np.linalg.lstsq(design[good],1/depths[good],rcond=None)[0]
    return fit, good


def rear_layer_plane(design, depths, voxel):
    """Extend a supported rear surface under a clearly separate foreground rim."""
    if len(depths) < 12:
        return None, None
    order = np.argsort(depths)
    gaps = np.diff(depths[order])
    split = int(np.argmax(gaps[5:-5])) + 6
    if gaps[split-1] < 4 * voxel:
        return None, None
    front, rear = order[:split], order[split:]
    if np.linalg.matrix_rank(design[rear]) < 3:
        return None, None
    fit = np.linalg.lstsq(design[rear], 1/depths[rear], rcond=None)[0]
    values = design @ fit
    if np.any(values <= 0):
        return None, None
    residual = np.abs(1/values[rear] - depths[rear])
    good = rear[residual <= 1.5*voxel]
    if len(good) < max(6, .75*len(rear)):
        return None, None
    if np.any(1/values[front] - depths[front] < 3*voxel):
        return None, None
    support = np.zeros(len(depths), dtype=bool)
    support[good] = True
    return fit, support


def extend_small_gaps(mesh, camera, crop, width=950, max_pixels=48, voxel=.002,
                      dominant_rim=False, rear_layer=False, overlap_pixels=.20):
    rays = rays_for_view(camera, width=width)
    directions = rays.numpy()[..., 3:].astype(float)
    origin = np.asarray(camera["position"])
    depths, face_ids = cast(build_scene(mesh), rays)
    seen = np.isfinite(depths)
    unknown = binary_fill_holes(seen) & ~seen
    groups, count = label(unknown)
    available = np.unique(groups[crop][unknown[crop]])
    bounds = find_objects(groups)
    group_sizes = np.bincount(groups.ravel(), minlength=count+1)
    stats = {"candidate_components": int(len(available)), "accepted_components": 0,
             "accepted_pixels": 0, "rejected_size": 0, "rejected_rim": 0,
             "rejected_depth_discontinuity": 0}
    points, triangles, colors = [], [], []
    offset = 0
    color_input = np.asarray(mesh.vertex_colors)
    face_input = np.asarray(mesh.triangles)
    height, screen_width = seen.shape
    scale = screen_width / camera["width"]
    rot = np.asarray(camera["rotation"])
    radius = 3 if rear_layer else 2
    for group in available:
        if group_sizes[group] > max_pixels:
            stats["rejected_size"] += 1
            continue
        y_box, x_box = bounds[group-1]
        # Complete regions only. A boundary-connected region goes out of scope.
        if (y_box.start < crop[0].start or y_box.stop > crop[0].stop or
                x_box.start < crop[1].start or x_box.stop > crop[1].stop):
            stats["rejected_rim"] += 1
            continue
        if rear_layer and distance_transform_edt(
                np.pad(groups[y_box, x_box] == group, 1)).max() > max(1.5, width/950):
            stats["rejected_size"] += 1
            continue
        y0, x0 = max(0, y_box.start-radius), max(0, x_box.start-radius)
        window = np.s_[y0:y_box.stop+radius, x0:x_box.stop+radius]
        hole = groups[window] == group
        py, px = np.nonzero(hole)
        py, px = py+y0, px+x0
        rim = binary_dilation(hole, iterations=radius) & seen[window]
        ry, rx = np.nonzero(rim)
        ry, rx = ry+y0, rx+x0
        cx, cy = px.mean(), py.mean()
        left = rx < cx
        upper = ry < cy
        if not all(np.count_nonzero(q) >= 2 for q in (left, ~left, upper, ~upper)):
            stats["rejected_rim"] += 1
            continue
        design = np.column_stack((rx-cx, ry-cy, np.ones(len(rx))))
        if rear_layer:
            fitted, support = rear_layer_plane(design, depths[ry, rx], voxel)
        else:
            fitted, support = supported_plane(design,depths[ry,rx],1.5*voxel,dominant_rim)
        if fitted is None:
            stats["rejected_depth_discontinuity"] += 1
            continue
        ry, rx = ry[support], rx[support]

        # Extend the patch into the visible rim. Interior edges share vertex indices.
        corners = {}
        quads = []
        for x, y in zip(px, py):
            row = []
            for qx,qy in ((x,y),(x+1,y),(x+1,y+1),(x,y+1)):
                key = (int(qx),int(qy))
                if key not in corners:
                    corners[key] = len(corners)
                row.append(corners[key])
            quads.append(row)
        xy = np.asarray(list(corners), dtype=float) - .5
        displacement = xy - [cx,cy]
        xy += np.clip(displacement, -.5, .5) * (2 * overlap_pixels)
        field = np.column_stack([xy[:,0]-cx,xy[:,1]-cy,np.ones(len(xy))]) @ fitted
        if (field <= 0).any():
            stats["rejected_depth_discontinuity"] += 1
            continue
        camera_direction = np.column_stack([(xy[:,0]-screen_width/2)/(camera["fx"]*scale),
                                             (xy[:,1]-height/2)/(camera["fy"]*scale),
                                             np.ones(len(xy))])
        world = origin + (camera_direction @ rot.T) / field[:,None]
        quads = np.asarray(quads)
        faces = np.concatenate([quads[:,[0,2,1]],quads[:,[0,3,2]]]) + offset
        face_ids_rim = np.unique(face_ids[ry,rx])
        rim_color = color_input[np.unique(face_input[face_ids_rim])].mean(axis=0)
        offset += len(world)
        points.append(world)
        triangles.append(faces)
        colors.append(np.broadcast_to(rim_color,world.shape))
        stats["accepted_components"] += 1
        stats["accepted_pixels"] += len(px)
    if not points:
        return mesh, stats
    patch = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.concatenate(points)),
        o3d.utility.Vector3iVector(np.concatenate(triangles)))
    patch.vertex_colors = o3d.utility.Vector3dVector(np.concatenate(colors))
    patch.compute_vertex_normals()
    stats["triangles_added"] = len(patch.triangles)
    return mesh + patch, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dominant-rim", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    base = MESHES/"ggs_baseline/scan83"
    original = MESHES/"local_tsdf_repair_20261130/scan83_face_halo/recon_post.ply"
    donor = base/"recon_post.ply"
    output = args.out/"recon_post.ply"
    camera = next(c for c in json.loads((base/"cameras.json").read_text()) if c["img_name"] == "0000")
    crop = np.s_[172:388,145:317]
    mesh = o3d.io.read_triangle_mesh(str(original))
    started = perf_counter()
    repaired, stats = extend_small_gaps(mesh,camera,crop,dominant_rim=args.dominant_rim)
    stats["repair_seconds"] = perf_counter()-started
    if not o3d.io.write_triangle_mesh(str(output), repaired):
        raise OSError(output)

    paths = (donor, original, output)
    scenes = [build_scene(o3d.io.read_triangle_mesh(str(p))) for p in paths]
    checks = {}
    for width in (950, 1900):
        scale = width / 950
        region = tuple(slice(round(s.start*scale),round(s.stop*scale)) for s in crop)
        rays = rays_for_view(camera,width=width)
        ref,before,after = [np.isfinite(cast(scene,rays)[0])[region] for scene in scenes]
        candidates = ref & ~before
        checks[width] = {"remaining_before":int(candidates.sum()),
                         "recovered":int((candidates&after).sum()),"lost":int((before&~after).sum())}
    stats["coverage"] = checks
    (args.out/"receipt.json").write_text(json.dumps(stats,indent=2)+"\n")
    save_comparison(paths,camera,args.out/"comparison.png",
                   final_label="从周围网格延伸补片",middle_label="上版面部定向补片")
    panel = Image.new("RGB",(740,313),"white")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",18)
    for i,(path,title) in enumerate(zip(paths,("GGS 基线","上版面部定向补片","从周围网格延伸补片"))):
        rgb,_ = render(path,camera)
        panel.paste(Image.fromarray(rgb).crop((115,135,355,415)),(250*i,33))
        draw.text((250*i+2,3),title,font=font,fill="#183536")
    panel.save(args.out/"face_comparison.png")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
