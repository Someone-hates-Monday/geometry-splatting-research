"""Patch narrow, two-layer scan83 nose gaps without moving the foreground surface."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_fill_holes

from pilot_baseline_face_patch import MESHES, build_scene, cast, rays_for_view, render
from pilot_face_rim_extension import extend_small_gaps
from pilot_scan83_mesh_blocks import read_mesh


def nose_crop(width):
    factor = width / 950
    return np.s_[round(243*factor):round(316*factor), round(214*factor):round(270*factor)]


def finish_two_gaps(mesh, camera):
    """Local scan83 edit with two manually located, continuous rear-surface patches."""
    width = 2850
    grid = rays_for_view(camera, width=width)
    depth, face_ids = cast(build_scene(mesh), grid)
    faces, colors = np.asarray(mesh.triangles), np.asarray(mesh.vertex_colors)
    height = depth.shape[0]
    scale = width / 950
    camera_scale = width / camera["width"]
    rotation = np.asarray(camera["rotation"])
    origin = np.asarray(camera["position"])
    patches, audit = [], []
    for name, center, axes, slope in (
            ("nose upper edge", (263.2, 248.4), (3.6, 2.7), 0.0),
            ("nose left edge", (225.7, 281.9), (1.45, 9.0), .29)):
        x, y = np.asarray(center) * scale
        rx, ry = np.asarray(axes) * scale
        yy, xx = np.mgrid[int(y-ry-7):int(y+ry+8), int(x-rx-ry*slope-7):int(x+rx+ry*slope+8)]
        distances = ((xx-x-slope*(yy-y))/rx)**2 + ((yy-y)/ry)**2
        z = depth[yy, xx]
        rear = (distances > .60) & (distances < 2.2) & np.isfinite(z) & (z > 2.475)
        zz = z[rear].astype(float)
        if len(zz) < 12:
            raise RuntimeError(f"No supported back surface for {name}")
        xy = np.column_stack([(xx[rear]-x)/scale, (yy[rear]-y)/scale])
        design = np.column_stack((xy, np.ones(len(xy))))
        fit = np.linalg.lstsq(design, 1/zz, rcond=None)[0]
        good = np.abs(1/(design @ fit)-zz) < .004
        if good.sum() < .65*len(zz):
            raise RuntimeError(f"Rear surface does not support a local plane for {name}")
        fit = np.linalg.lstsq(design[good], 1/zz[good], rcond=None)[0]
        angle = np.linspace(0, 2*np.pi, 32, endpoint=False)
        dy = ry*np.sin(angle)
        rim = np.column_stack([rx*np.cos(angle)+slope*dy, dy])
        offsets = np.vstack([[0, 0], rim])
        patch_depth = 1/(np.column_stack([offsets/scale, np.ones(len(offsets))]) @ fit)
        if patch_depth.min() < 2.475 or patch_depth.max() > zz.max()+.006:
            raise RuntimeError(f"Patch leaves the supported rear layer for {name}")
        image_xy = offsets + [x, y]
        directions = np.column_stack([(image_xy[:, 0]-width/2)/(camera["fx"]*camera_scale),
                                      (image_xy[:, 1]-height/2)/(camera["fy"]*camera_scale),
                                      np.ones(len(image_xy))])
        world = origin + (directions @ rotation.T)*patch_depth[:, None]
        indices = np.arange(1, len(world))
        triangles = np.column_stack([np.zeros(len(rim), dtype=int), np.roll(indices, -1), indices])
        patch = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(world),
                                         o3d.utility.Vector3iVector(triangles))
        sample_faces = np.unique(face_ids[yy[rear][good], xx[rear][good]])
        color = np.median(colors[np.unique(faces[sample_faces])], axis=0)
        patch.vertex_colors = o3d.utility.Vector3dVector(np.broadcast_to(color, world.shape))
        patch.compute_vertex_normals()
        patches.append(patch)
        audit.append({"region": name, "center_950": center, "rear_samples": int(good.sum()),
                      "added_faces": len(triangles)})
    return mesh + patches[0] + patches[1], audit


def compare(paths, camera, output, finish):
    box = (198, 229, 301, 328)
    panel_size = (309, 297)
    figure = Image.new("RGB", (len(paths)*321-12, 339), "white")
    draw = ImageDraw.Draw(figure)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
    titles = ("GGS 基线", "上版鼻缘补片", "补最后两处") if finish else (
        "GGS 基线", "微孔修补", "追加鼻缘补片")
    for i, (path, title) in enumerate(zip(paths, titles)):
        image, _ = render(path, camera)
        figure.paste(Image.fromarray(image).crop(box).resize(panel_size, Image.Resampling.LANCZOS),
                     (i*321, 42))
        draw.text((i*321+4, 5), title, font=font, fill="#183536")
    figure.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overlap", type=float, default=.20,
                        help="Patch overlap in source-grid pixels.")
    parser.add_argument("--extra-sampling", action="store_true",
                        help="Also resolve seams detected on the 2375-pixel grid.")
    parser.add_argument("--finish-two", action="store_true",
                        help="Finish two identified nose gaps in the prior output.")
    args = parser.parse_args()
    if not 0 <= args.overlap <= 1:
        parser.error("overlap must be between zero and one source pixel")
    args.out.mkdir(parents=True, exist_ok=False)
    base = MESHES / "ggs_baseline/scan83"
    camera = next(c for c in json.loads((base/"cameras.json").read_text()) if c["img_name"] == "0000")
    result = before = read_mesh(args.input)
    stages, started = [], perf_counter()
    if args.finish_two:
        result, stages = finish_two_gaps(before, camera)
    else:
        for width in ((2850, 2375, 1900) if args.extra_sampling else (2850, 1900)):
            result, info = extend_small_gaps(result, camera, nose_crop(width), width=width,
                                             max_pixels=100, rear_layer=True,
                                             overlap_pixels=args.overlap)
            stages.append(dict(width=width, **info))
    runtime = perf_counter()-started
    output = args.out / "recon_post.ply"
    if not o3d.io.write_triangle_mesh(str(output), result):
        raise OSError(output)
    paths = [base/"recon_post.ply", args.input, output]
    scenes = [build_scene(read_mesh(path)) for path in paths]
    checks = {}
    for width in (950, 1900, 2375, 2850, 3325):
        rays, crop = rays_for_view(camera, width=width), nose_crop(width)
        ref_map, old_map, new_map = [cast(scene, rays)[0] for scene in scenes]
        ref, old, new = [depth[crop] for depth in (ref_map, old_map, new_map)]
        enclosed = []
        for depth in (old_map, new_map):
            observed = np.isfinite(depth)
            enclosed.append(int((binary_fill_holes(observed) & ~observed)[crop].sum()))
        visible = np.isfinite(old)
        changed = visible & (new < old - .0005)
        checks[width] = {"missing_before": int((np.isfinite(ref) & ~visible).sum()),
                         "missing_after": int((np.isfinite(ref) & ~np.isfinite(new)).sum()),
                         "enclosed_voids_before_after": enclosed,
                         "previously_visible_depth_changed_more_than_quarter_voxel": int(changed.sum()),
                         "foreground_depth_changed_more_than_quarter_voxel": int((changed & (old < 2.47)).sum())}
    receipt = {"repair_seconds": runtime, "added_triangles": len(result.triangles)-len(before.triangles),
               "overlap_in_source_pixels": args.overlap, "stages": stages, "coverage": checks}
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    compare(paths, camera, args.out/"nose_comparison.png", args.finish_two)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
