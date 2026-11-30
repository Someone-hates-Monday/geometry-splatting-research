"""Test whether locally borrowing baseline triangles covers scan83 face pinholes."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import open3d as o3d
from scipy.ndimage import binary_erosion, binary_fill_holes
from PIL import Image, ImageDraw, ImageFont

PAPER = Path(__file__).resolve().parents[2] / "handoff" / "geometry_paper"
sys.path.insert(0, str(PAPER))
from render_work_examples import MESHES, render


def build_scene(mesh):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def cast(scene, rays):
    result = scene.cast_rays(rays)
    return result["t_hit"].numpy(), result["primitive_ids"].numpy()


def rays_for_view(camera, width=950, fov_scale=1):
    height = round(width * camera["height"] / camera["width"])
    yy, xx = np.mgrid[:height, :width]
    scale = width / camera["width"] / fov_scale
    directions = np.stack([(xx - width / 2) / (camera["fx"] * scale),
                           (yy - height / 2) / (camera["fy"] * scale),
                           np.ones_like(xx)], axis=-1) @ np.array(camera["rotation"]).T
    origins = np.broadcast_to(camera["position"], directions.shape)
    return o3d.core.Tensor(np.concatenate([origins, directions], axis=-1).astype("float32"))


def save_comparison(paths, camera, path, final_label="窄带网格＋基线局部面",
                    middle_label="窄带融合网格"):
    images, masks = zip(*(render(p, camera, width=1100, fov_scale=1.5) for p in paths))
    y, x = np.nonzero(np.logical_or.reduce(masks))
    left, right = max(0, x.min() - 10), min(images[0].shape[1], x.max() + 11)
    top, bottom = max(0, y.min() - 10), min(images[0].shape[0], y.max() + 11)
    width, height = int(right - left), int(bottom - top)
    gap, header = 14, 44
    figure = Image.new("RGB", (3 * width + 2 * gap, height + header), "white")
    draw = ImageDraw.Draw(figure)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 25)
    titles = ("GGS 基线", middle_label, final_label)
    for i, (pixels, label) in enumerate(zip(images, titles)):
        x = i * (width + gap)
        draw.text((x + 3, 3), label, fill="#183536", font=font)
        figure.paste(Image.fromarray(pixels[top:bottom, left:right]), (x, header))
    figure.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--multiview", action="store_true")
    parser.add_argument("--coverage-completion", action="store_true",
                        help="Borrow every baseline face observed through a gap in all cameras")
    parser.add_argument("--match-display-grid", action="store_true",
                        help="Validate coverage on the exact pixel grid used by the comparison figure")
    parser.add_argument("--view-stride", type=int, default=8)
    args = parser.parse_args()
    if args.match_display_grid and not args.coverage_completion:
        parser.error("--match-display-grid requires --coverage-completion")
    if args.view_stride < 2:
        parser.error("--view-stride must leave room for check views")
    args.out.mkdir(parents=True, exist_ok=False)
    baseline, narrow = [MESHES / m / "scan83" for m in ("ggs_baseline", "ggs_pipeline")]
    donor_path = baseline / "recon_post.ply"
    narrow_path = narrow / "recon_post.ply"
    base, main_mesh, aligned = map(lambda p: o3d.io.read_triangle_mesh(str(p)),
                                  (donor_path, narrow_path, narrow / "recon_aligned.ply"))
    cameras, narrow_cameras = [
        {c["img_name"]: c for c in json.loads((p / "cameras.json").read_text())}
        for p in (baseline, narrow)
    ]
    if cameras != narrow_cameras or not np.array_equal(main_mesh.triangles, aligned.triangles):
        raise ValueError("Camera or alignment indices do not match")
    base_scene, main_scene = build_scene(base), build_scene(main_mesh)
    roi = np.s_[172:388, 145:317]  # cheek, eye and beard, selected in camera 0000
    selection_views = (sorted(cameras) if args.coverage_completion else
                       sorted(cameras)[::args.view_stride] if args.multiview else ["0000"])
    check_views = sorted(cameras)[args.view_stride // 2::args.view_stride] if args.multiview else []
    camera = cameras["0000"]
    selection_grid = {"width":1100,"fov_scale":1.5} if args.match_display_grid else {}
    donor_ids = []
    for view in selection_views:
        rays = rays_for_view(cameras[view], **selection_grid)
        t_main, _ = cast(main_scene, rays)
        t_base, ids_base = cast(base_scene, rays)
        missing = ~np.isfinite(t_main)
        baseline_visible = np.isfinite(t_base)
        if args.coverage_completion:
            donor_ids.append(ids_base[missing & baseline_visible])
        elif args.multiview:
            interior = binary_fill_holes(~missing)
            support = binary_erosion(baseline_visible, iterations=2)
            mask = missing & interior & support
            donor_ids.append(ids_base[mask])
        else:
            donor_ids.append(ids_base[roi][missing[roi] & baseline_visible[roi]])
    selected = np.unique(np.concatenate(donor_ids))
    if not len(selected):
        raise ValueError("No donor hit intersects an uncovered ray in the face region")
    faces = np.asarray(base.triangles)[selected]
    indices, packed = np.unique(faces, return_inverse=True)
    points = np.asarray(base.vertices)[indices]
    colors = np.asarray(base.vertex_colors)[indices]
    normals = np.asarray(base.vertex_normals)[indices]
    patch = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(points),
                                      o3d.utility.Vector3iVector(packed.reshape(-1, 3)))
    patch.vertex_colors = o3d.utility.Vector3dVector(colors)
    patch.vertex_normals = o3d.utility.Vector3dVector(normals)
    hybrid = main_mesh + patch
    native_path = args.out / "hybrid_native.ply"
    if not o3d.io.write_triangle_mesh(str(native_path), hybrid):
        raise OSError(native_path)

    native = np.asarray(main_mesh.vertices)
    aligned_points = np.asarray(aligned.vertices)
    design = np.column_stack([native, np.ones(len(native))])
    transform = np.linalg.lstsq(design[::73], aligned_points[::73], rcond=None)[0]
    alignment_residual = np.max(np.linalg.norm(design[::73] @ transform - aligned_points[::73], axis=1))
    if alignment_residual > .001:
        raise ValueError("Stored vertex correspondence does not recover the DTU alignment")
    patch.vertices = o3d.utility.Vector3dVector(np.column_stack([points, np.ones(len(points))]) @ transform)
    patch.vertex_normals = o3d.utility.Vector3dVector()
    aligned_path = args.out / "hybrid_aligned.ply"
    if not o3d.io.write_triangle_mesh(str(aligned_path), aligned + patch):
        raise OSError(aligned_path)
    label = "基线覆盖补齐" if args.coverage_completion else "窄带网格＋基线局部面"
    save_comparison((donor_path, narrow_path, native_path), camera,
                    args.out / "comparison.png", final_label=label)
    hybrid_scene = build_scene(hybrid)
    per_view = {}
    for view in selection_views + check_views:
        rays = rays_for_view(cameras[view])
        t_main, _ = cast(main_scene, rays)
        t_base, _ = cast(base_scene, rays)
        t_hybrid, _ = cast(hybrid_scene, rays)
        all_missing = ~np.isfinite(t_main)
        face_missing = all_missing[roi] & np.isfinite(t_base[roi])
        interior_missing = binary_fill_holes(~all_missing) & all_missing
        donor_supported = interior_missing & binary_erosion(np.isfinite(t_base), iterations=2)
        per_view[view] = {
            "face_donor_supported_missing": int(face_missing.sum()),
            "face_recovered": int((face_missing & np.isfinite(t_hybrid[roi])).sum()),
            "all_interior_missing": int(interior_missing.sum()),
            "donor_supported_interior_missing": int(donor_supported.sum()),
            "donor_supported_interior_recovered": int((donor_supported & np.isfinite(t_hybrid)).sum()),
            "all_interior_recovered": int((interior_missing & np.isfinite(t_hybrid)).sum()),
            "all_donor_supported_missing": int((all_missing & np.isfinite(t_base)).sum()),
            "all_donor_supported_recovered": int((all_missing & np.isfinite(t_base) & np.isfinite(t_hybrid)).sum()),
        }
    presentation = {}
    if args.coverage_completion:
        for view in ("0000", "0008", "0016"):
            rays = rays_for_view(cameras[view], width=1100, fov_scale=1.5)
            hits_base, hits_main, hits_hybrid = [
                np.isfinite(cast(scene, rays)[0]) for scene in (base_scene, main_scene, hybrid_scene)
            ]
            eligible = hits_base & ~hits_main
            presentation[view] = {"baseline_supported_gaps": int(eligible.sum()),
                                  "recovered": int((eligible & hits_hybrid).sum())}
    added_area = patch.get_surface_area()  # patch and aligned mesh are in evaluation coordinates
    receipt = {"scan": 83, "face_roi_xyxy": [145, 172, 317, 388],
               "donor_triangles": int(len(selected)), "original_triangles": len(main_mesh.triangles),
               "donor_fraction_of_combined_surface_area": float(added_area / (aligned.get_surface_area() + added_area)),
               "selection_views": selection_views, "check_views": check_views,
               "per_view": per_view, "selection_grid": selection_grid, "presentation_grid": presentation, "alignment_residual_mm": float(alignment_residual)}
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
