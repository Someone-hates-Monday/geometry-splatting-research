"""Compare scan83 mesh repairs at fixed cameras and sampling grids."""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

from pilot_baseline_face_patch import MESHES, build_scene, cast, rays_for_view, render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, action="append", required=True)
    parser.add_argument("--label", action="append")
    args = parser.parse_args()
    baseline = MESHES / "ggs_baseline" / "scan83"
    cameras = {c["img_name"]: c for c in json.loads((baseline / "cameras.json").read_text())}
    paths = [baseline / "recon_post.ply", *args.mesh]
    scenes = [build_scene(o3d.io.read_triangle_mesh(str(p))) for p in paths]
    coverage = {}
    for view, width, face_only in [("0000", 950, True), ("0000", 1900, True),
                                   ("0008", 950, False), ("0016", 950, False)]:
        rays = rays_for_view(cameras[view], width=width)
        hits = np.array([np.isfinite(cast(scene, rays)[0]) for scene in scenes])
        if face_only:
            factor = width // 950
            hits = hits[:, 172*factor:388*factor, 145*factor:317*factor]
        missing = hits[0] & ~hits[1:]
        coverage[f"{view}_{width}"] = {
            "missing": np.count_nonzero(missing, axis=(1, 2)).tolist(),
            "recovered": np.count_nonzero(missing[:-1] & ~missing[1:], axis=(1, 2)).tolist(),
            "newly_uncovered": np.count_nonzero(missing[1:] & ~missing[:-1], axis=(1, 2)).tolist(),
        }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "coverage_check.json").write_text(json.dumps(coverage, indent=2) + "\n")
    if args.label is None:
        return
    if len(args.label) != len(args.mesh):
        parser.error("provide one --label for every --mesh")
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 24)
    for crop in (False, True):
        images, masks = zip(*(render(p, cameras["0000"], width=950 if crop else 1100,
                                     fov_scale=1 if crop else 1.5) for p in paths))
        if crop:
            left, top, right, bottom = 135, 160, 327, 400
        else:
            yy, xx = np.nonzero(np.logical_or.reduce(masks))
            left, top = max(0, xx.min()-8), max(0, yy.min()-8)
            right, bottom = min(images[0].shape[1], xx.max()+9), min(images[0].shape[0], yy.max()+9)
        width, height = right-left, bottom-top
        gap, header = 12, 44
        plate = Image.new("RGB", (len(paths)*(width+gap)-gap, height+header), "white")
        draw = ImageDraw.Draw(plate)
        for i, (image, label) in enumerate(zip(images, ["GGS 基线", *args.label])):
            x = i*(width+gap)
            draw.text((x+3, 6), label, fill="#183536", font=font)
            plate.paste(Image.fromarray(image[top:bottom, left:right]), (x, header))
        plate.save(args.out / ("face_comparison.png" if crop else "comparison.png"))


if __name__ == "__main__":
    main()
