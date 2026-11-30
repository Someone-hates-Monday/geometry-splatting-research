"""Render archived DTU mesh pairs with the same camera, lighting and crop."""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MESHES = ROOT / "unified_geometry_gs" / "output_compare"
METRICS = HERE.parent / "defense_support_20261119" / "results"
MODES = ("ggs_baseline", "ggs_pipeline")
TYPES = {"double": "<f8", "float": "<f4", "uchar": "u1"}


def read_mesh(path):
    with path.open("rb") as f:
        fields = []
        element = None
        for raw in f:
            parts = raw.decode("ascii").split()
            if parts[0] == "end_header":
                break
            if parts[0] == "element":
                element, count = parts[1], int(parts[2])
                if element == "vertex":
                    n_vertices = count
                elif element == "face":
                    n_faces = count
            if parts[0] == "property" and element == "vertex":
                fields.append((parts[2], TYPES[parts[1]]))
        verts = np.fromfile(f, np.dtype(fields), n_vertices)
        faces = np.fromfile(f, np.dtype([("n", "u1"), ("ids", "<u4", (3,))]), n_faces)
    if len(faces) != n_faces or not np.all(faces["n"] == 3):
        raise ValueError(f"Expected binary Open3D triangle mesh: {path}")
    cols = lambda names: np.column_stack([verts[name] for name in names])
    return cols("xyz"), cols(("nx", "ny", "nz")), cols(("red", "green", "blue")), faces["ids"]


@njit(cache=True)
def raster(projected, shade, faces, width, height):
    image = np.full((height, width, 3), 250, dtype=np.uint8)
    depth = np.full((height, width), np.inf)
    for a, b, c in faces:
        ax, ay, az = projected[a]
        bx, by, bz = projected[b]
        cx, cy, cz = projected[c]
        if min(az, bz, cz) <= 0:
            continue
        denominator = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denominator) < 1e-9:
            continue
        for y in range(max(0, int(np.ceil(min(ay, by, cy)))),
                       min(height, int(np.floor(max(ay, by, cy))) + 1)):
            for x in range(max(0, int(np.ceil(min(ax, bx, cx)))),
                           min(width, int(np.floor(max(ax, bx, cx))) + 1)):
                u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / denominator
                v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / denominator
                w = 1 - u - v
                if min(u, v, w) < -1e-8:
                    continue
                z = 1 / (u / az + v / bz + w / cz)
                if z < depth[y, x]:
                    depth[y, x] = z
                    image[y, x] = (u / az * shade[a] + v / bz * shade[b] + w / cz * shade[c]) * z
    return image, np.isfinite(depth)


def render(path, camera, width=950, fov_scale=1):
    points, normals, colors, faces = read_mesh(path)
    rotation = np.asarray(camera["rotation"])
    points = (points - camera["position"]) @ rotation
    normals = normals @ rotation
    light = np.array([-.36, -.27, -.89])
    diffuse = np.clip(np.abs(normals @ light), 0, 1)
    shade = colors * (.49 + .51 * diffuse[:, None])
    height = round(width * camera["height"] / camera["width"])
    scale = width / camera["width"] / fov_scale
    x = points[:, 0] / points[:, 2] * camera["fx"] * scale + width / 2
    y = points[:, 1] / points[:, 2] * camera["fy"] * scale + height / 2
    return raster(np.column_stack([x, y, points[:, 2]]), shade, faces, width, height)


def assemble(scan, view, out, fusion_pair=False):
    modes = ("ggs_ablate_no_dn", "ggs_ex_trunc4") if fusion_pair else MODES
    labels = ["8 体素融合", "4 体素融合"] if fusion_pair else ["GGS 基线", "窄带融合 GGS"]
    paths = [MESHES / mode / f"scan{scan}" for mode in modes]
    camera_files = [p / "cameras.json" for p in paths]
    cameras = [next(c for c in json.loads(p.read_text()) if c["img_name"] == view)
               for p in camera_files if p.is_file()]
    if any(camera != cameras[0] for camera in cameras[1:]):
        raise ValueError(f"Unmatched camera scan{scan}/{view}")
    source = ROOT / "dtu" / "DTU" / f"scan{scan}" / "images" / f"{view}.png"
    with Image.open(source) as image:
        photo = image.convert("RGB")
    pairs = [render(p / "recon_post.ply", cameras[0]) for p in paths]
    height, width = pairs[0][0].shape[:2]
    images = [photo.resize((width, height), Image.Resampling.LANCZOS),
              *[Image.fromarray(rgb) for rgb, _ in pairs]]
    ys, xs = np.nonzero(pairs[0][1] | pairs[1][1])
    border = 12
    box = (max(0, min(xs)-border), max(0, min(ys)-border),
           min(width, max(xs)+border+1), min(height, max(ys)+border+1))
    images = [im.crop(box) for im in images]
    w, h = images[0].size
    gap, header, footer = 16, 48, 45
    panel = Image.new("RGB", (3*w+2*gap, h+header+footer), "white")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 26)
    for i, (im, title) in enumerate(zip(images, ["参考照片", *labels])):
        x = i*(w+gap)
        draw.text((x+2, 4), title, fill="#183536", font=font)
        panel.paste(im, (x, header))
    if fusion_pair:
        a, b = [json.loads((p / "vis" / "results.json").read_text()) for p in paths]
    else:
        a, b = [json.loads((METRICS / mode / f"scan{scan}" / "results.json").read_text())
                for mode in modes]
    deltas = [b[k]-a[k] for k in ("mean_d2s", "mean_s2d", "overall")]
    summary = f"scan{scan} / {view}   d2s {deltas[0]:+.5f}    s2d {deltas[1]:+.5f}    overall {deltas[2]:+.5f} mm"
    draw.text((2, header+h+6), summary, fill="#125D58", font=font)
    panel.save(out / f"scan{scan}_{view}_work.png")


def assemble_patch_comparison(patched_mesh, out):
    source = MESHES / "ggs_ablate_no_dn/scan24"
    view = "0008"
    cameras = json.loads((source / "cameras.json").read_text())
    camera = next(c for c in cameras if c["img_name"] == view)
    original = MESHES / "ggs_ex_trunc4/scan24/recon_post.ply"
    before, seen_before = render(original, camera, width=1440, fov_scale=1.68)
    after, seen_after = render(patched_mesh, camera, width=1440, fov_scale=1.68)
    occupied = seen_before | seen_after
    added = seen_after & ~seen_before
    rows, cols = np.nonzero(occupied)
    border = 24
    top, bottom = max(0, rows.min()-border), min(len(occupied), rows.max()+border+1)
    left, right = max(0, cols.min()-border), min(occupied.shape[1], cols.max()+border+1)
    height, width = bottom-top, right-left
    header, gap = 48, 24
    panel = Image.new("RGB", (2 * width + gap, height + header), "white")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 31)
    for i, (array, title) in enumerate(zip((before, after),
            ("四体素原网格", "四体素加局部补片"))):
        x = i * (width + gap)
        draw.text((x+8, 4), title, fill="#183536", font=font)
        panel.paste(Image.fromarray(array[top:bottom, left:right]), (x, header))
    panel.save(out / "scan24_patch_comparison.png")
    print(json.dumps({"view": view, "crop_xywh": [int(left), int(top), int(width), int(height)],
                      "original_covered_pixels": int(seen_before.sum()),
                      "newly_covered_pixels": int(added.sum())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("scans", type=int, nargs="*")
    parser.add_argument("--patch-mesh", type=Path, help="Render a scan24 supplement from the pilot output")
    parser.add_argument("--view", default="0000")
    parser.add_argument("--fusion-pair", action="store_true", help="Compare the archived 8h and 4h extracts")
    args = parser.parse_args()
    if not args.scans and args.patch_mesh is None:
        parser.error("provide one or more scans, or --patch-mesh")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.patch_mesh is not None:
        assemble_patch_comparison(args.patch_mesh, args.out)
    for scan in args.scans:
        assemble(scan, args.view, args.out, args.fusion_pair)
