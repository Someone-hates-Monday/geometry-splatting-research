"""Build an offline gallery from COLMAP, GGS stage_visuals and extraction outputs."""
import argparse
import html
import json
import os
from pathlib import Path
import sys
import shutil
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from render_work_examples import render

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "unified_geometry_gs/scene"))
from colmap_loader import read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary


def center_preview(xyz, colors, camera, width=900):
    p = (xyz - camera["position"]) @ np.asarray(camera["rotation"])
    p, colors = p[p[:, 2] > 0], colors[p[:, 2] > 0]
    height = round(width * camera["height"] / camera["width"])
    scale = width / camera["width"]
    x = np.rint(p[:, 0] / p[:, 2] * camera["fx"] * scale + width / 2).astype(int)
    y = np.rint(p[:, 1] / p[:, 2] * camera["fy"] * scale + height / 2).astype(int)
    order = np.argsort(-p[:, 2])
    order = order[(x[order] >= 0) & (x[order] < width) & (y[order] >= 0) & (y[order] < height)]
    image = np.full((height, width, 3), 27, dtype=np.uint8)
    image[y[order], x[order]] = colors[order]
    return Image.fromarray(image)


def gaussian_centers(path):
    with path.open("rb") as f:
        fields = []
        for line in f:
            words = line.split()
            if words[:2] == [b"element", b"vertex"]:
                count = int(words[2])
            if words[:1] == [b"property"]:
                if words[1] != b"float":
                    raise ValueError(f"Expected GGS float32 Gaussian PLY: {path}")
                fields.append((words[2].decode(), "<f4"))
            if line.strip() == b"end_header":
                break
        data = np.memmap(path, mode="r", offset=f.tell(), dtype=fields, shape=(count,))
        xyz = np.column_stack([data[k] for k in "xyz"])
        dc = np.column_stack([data[f"f_dc_{i}"] for i in range(3)])
        return xyz, (np.clip(.5 + .28209479 * dc, 0, 1) * 255).astype("uint8")


def build(scene, model, output, extraction, repaired):
    index = []
    def add(title, filename, *assets):
        index.append((title, output / filename, assets))

    sparse = scene / "sparse/0"
    frames = sorted(read_extrinsics_binary(sparse / "images.bin").values(), key=lambda c: c.name)
    intrinsics = read_intrinsics_binary(sparse / "cameras.bin")
    xyz, rgb, _ = read_points3D_binary(sparse / "points3D.bin")
    stages = sorted(output.glob("iteration_*/stage.json"), key=lambda p: int(p.parent.name.split("_")[1]))
    if not stages:
        raise ValueError("Run stage_visuals.py first or supply a training stage_visuals directory")
    view = json.loads(stages[0].read_text())["camera"]
    ref = next(c for c in frames if Path(c.name).stem == view)
    cameras = json.loads((model / "cameras.json").read_text())
    cam = next(c for c in cameras if c["img_name"] == view)
    def photo(frame):
        return Image.open(scene / "images" / frame.name).convert("RGB")
    photo(ref).save(output / "input.png")
    originals = output / "originals"
    originals.mkdir(exist_ok=True)
    ref_copy = originals / Path(ref.name).name
    shutil.copyfile(scene / "images" / ref.name, ref_copy)
    add("输入照片", "input.png", ref_copy)
    def tracks(frame):
        return {int(k): xy for k, xy in zip(frame.point3D_ids, frame.xys) if k >= 0}
    a = tracks(ref)
    other = max((c for c in frames if c.id != ref.id), key=lambda c: len(a.keys() & tracks(c).keys()))
    b = tracks(other)
    common = sorted(a.keys() & b.keys())
    if not common:
        raise ValueError("Reference camera has no shared triangulated tracks")
    pair = Image.new("RGB", (1200, 500), "#171d25")
    draw = ImageDraw.Draw(pair)
    for i, frame in enumerate((ref, other)):
        im = photo(frame)
        im.thumbnail((600, 500))
        pair.paste(im, (600*i, 0))
        camera = intrinsics[frame.camera_id]
        coords = a if i == 0 else b
        coords.update({k: (600*i + p[0]*im.width/camera.width, p[1]*im.height/camera.height)
                       for k, p in coords.items()})
    for i, key in enumerate(np.random.default_rng(0).choice(common, min(24, len(common)), replace=False)):
        color = ("#39efd2", "#ffc958", "#ff7896")[i % 3]
        draw.line([a[key], b[key]], fill=color, width=2)
        for x, y in (a[key], b[key]):
            draw.ellipse((x-3,y-3,x+3,y+3), fill=color)
    draw.text((12,478), f"{ref.name} / {other.name}    {len(common)} shared triangulated tracks", fill="white")
    pair.save(output / "tracks.png")
    other_copy = originals / Path(other.name).name
    shutil.copyfile(scene / "images" / other.name, other_copy)
    add("双视角匹配轨迹", "tracks.png", ref_copy, other_copy, sparse / "images.bin")
    fig = plt.figure(figsize=(6, 4.5))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(*xyz.T, c=rgb/255, s=.6, depthshade=False)
    centers = np.array([c["position"] for c in cameras])
    axes = np.array([np.asarray(c["rotation"])[:, 2] for c in cameras])
    ax.scatter(*centers.T, c="#1a6085", s=8)
    ax.quiver(*centers.T, *axes.T, length=np.ptp(centers,axis=0).max()*.055, color="#1a6085")
    # Keep distant scene points from shrinking the calibrated camera array.
    bounds = np.vstack([centers, np.percentile(xyz, [2, 98], axis=0)])
    for axis, setter in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
        lo, hi = bounds[:, axis].min(), bounds[:, axis].max()
        pad = max((hi - lo) * .05, .01)
        setter(lo-pad, hi+pad)
    ax.set_box_aspect([max(np.ptp(v), .01) for v in (ax.get_xlim(), ax.get_ylim(), ax.get_zlim())])
    ax.set_axis_off()
    fig.savefig(output / "poses.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    add(f"相机位姿 · {len(cameras)} 个视角", "poses.png", model / "cameras.json")
    center_preview(xyz, rgb, cam).save(output / "sparse.png")
    add(f"稀疏点云 · {len(xyz):,} 点", "sparse.png", model / "input.ply")
    for stage in stages:
        meta = json.loads(stage.read_text())
        if meta["camera"] != view:
            raise ValueError("Checkpoints use different reference cameras")
        n = meta["iteration"]
        path = model / "point_cloud" / f"iteration_{n}" / "point_cloud.ply"
        folder = stage.parent.relative_to(output)
        if path.exists():
            pts, colors = gaussian_centers(path)
            center_preview(pts, colors, cam).save(output / folder / "centers.png")
            add(f"高斯中心 · 第 {n:,} 步", folder / "centers.png", path)
        add(f"高斯泼溅渲染 · 第 {n:,} 步", folder / "rgb.png", stage)
    folder = stages[-1].parent.relative_to(output)
    add("累积不透明度", folder / "alpha.png")
    add("中值深度 · 近处较亮", folder / "depth.png", output / folder / "median_depth.npy")
    add("渲染法向", folder / "normal.png")
    meshes = [(f"融合进度 · {int(p.stem.split('_')[1])}/{int(p.stem.split('_')[3])} 视角", p) for p in sorted((extraction / "fusion_stages").glob("*.ply"))]
    meshes += [("全部视角融合 · 零等值面", extraction / "recon.ply"), ("连通分量筛选后的网格", extraction / "recon_post.ply")]
    if repaired:
        meshes.append(("可选补洞 · 已归档网格", repaired))
    for i, (label, path) in enumerate(meshes):
        filename = f"mesh_{i:02d}.png"
        pixels, _ = render(path, cam)
        Image.fromarray(pixels).save(output / filename)
        add(label, filename, path)
    def link(p):
        return quote(Path(os.path.relpath(p, output)).as_posix())
    rows = []
    sheet = Image.new("RGB", (1080, ((len(index)+2)//3)*250), "#f6f5f1")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("msyh.ttc", 18)
    except OSError:
        font = ImageFont.load_default()
    for i, (label, preview, assets) in enumerate(index):
        x, y = (i%3)*360, (i//3)*250
        with Image.open(preview) as im:
            im.thumbnail((348,207))
            sheet.paste(im, (x+(360-im.width)//2,y+5+(207-im.height)//2))
        draw.text((x+8,y+219), f"{i+1:02d}  {label}", fill="#17354a", font=font)
        links = " · ".join(f'<a href="{link(p)}">{html.escape(p.name)}</a>' for p in assets)
        rows.append(f'<figure><a href="{link(preview)}"><img src="{link(preview)}"></a><figcaption>{i+1:02d}  {html.escape(label)}<br>{links}</figcaption></figure>')
    sheet.save(output / "overview.jpg", quality=94)
    (output / "index.html").write_text('<meta charset="utf-8"><title>GGS stage gallery</title><style>body{font:16px system-ui;color:#17354a;background:#f6f5f1}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}figure{margin:10px;background:white;padding:12px}img{width:100%;height:230px;object-fit:contain}</style><h1>GGS · '+html.escape(scene.name)+'</h1><main>'+''.join(rows)+'</main>', encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("scene", "model", "output", "extraction"):
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--repaired", type=Path)
    build(**vars(p.parse_args()))
