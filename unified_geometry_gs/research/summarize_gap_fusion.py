"""Collect per-view gap metrics and make matched-camera comparison plates."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion, label

from pilot_baseline_face_patch import MESHES, render
from pilot_multiscene_gap_fusion import mesh_at, build_scene, cast, rays_for_view


def largest(mask):
    ids, count = label(mask, structure=np.ones((3,3),dtype=int))
    return int(np.bincount(ids.ravel())[1:].max()) if count else 0


def main():
    base = MESHES/"multiscene_gap_fusion_20261130"
    rows = []
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
    for s in (37,40,55):
        name = f"scan{s}"
        root = base/name
        src = MESHES/"ggs_pipeline"/name
        cams = {c["img_name"]: c for c in json.loads((src/"cameras.json").read_text())}
        for branch in ("comparison","comparison_many","comparison_occlusion","comparison_silhouette",
                       "comparison_single","comparison_slope"):
            result = json.loads((root/branch/"metrics.json").read_text())
            for method, views in result["metrics"].items():
                for view, data in views.items():
                    rows.append(dict(scan=s,branch=branch,method=method,view=view,
                                     group="held" if view in result["held"] else "anchor",**data))
        cases = [("GGS 基线",MESHES/"ggs_baseline"/name/"recon_post.ply"),
                 ("窄带网格",src/"recon_post.ply"),
                 ("窄带＋多视角补面",root/"comparison_many/narrow_depth1.ply"),
                 ("宽带回填＋多视角补面",root/"comparison_many/wide_depth1.ply"),
                 ("窄带＋遮挡与轮廓检查",root/"comparison_silhouette/narrow_occlusion.ply"),
                 ("窄带＋轮廓约束补面",root/"comparison_single/narrow_single.ply"),
                 ("窄带＋局部斜面检查",root/"comparison_slope/narrow_occlusion.ply")]
        components = {}
        for title,path in cases:
            model = build_scene(mesh_at(path))
            components[title] = {}
            for view in result["anchors"] + result["held"]:
                rays = rays_for_view(cams[view],width=1425)
                visible = np.isfinite(cast(model,rays)[0])
                with Image.open(MESHES.parents[1]/"dtu/DTU"/name/"images"/(view+".png")) as im:
                    a=np.array(im.getchannel("A").resize(visible.shape[::-1],Image.Resampling.NEAREST))>=128
                components[title][view] = largest(binary_erosion(a,iterations=2)&~visible)
        (root/"largest_gaps.json").write_text(json.dumps(components,indent=2,ensure_ascii=False),encoding="utf-8")
        # Attribute residual holes using the native rendered depth and exact camera intrinsics.
        import open3d as o3d
        with np.load(root/"obs_many/0000.npz") as observation:
            dep,k,w2c = (observation[key] for key in ("depth","k","w2c"))
        c2w = np.linalg.inv(w2c)
        y,x = np.indices(dep.shape)
        d = np.stack([(x-k[2])/k[0],(y-k[3])/k[1],np.ones_like(x)],axis=-1) @ c2w[:3,:3].T
        rays = o3d.core.Tensor(np.concatenate([np.broadcast_to(c2w[:3,3],d.shape),d],axis=-1).astype("float32"))
        seen = np.isfinite(cast(build_scene(mesh_at(cases[4][1])),rays)[0])
        with Image.open(MESHES.parents[1]/"dtu/DTU"/name/"images/0000.png") as im:
            fg = np.array(im.getchannel("A").resize(dep.shape[::-1],Image.Resampling.NEAREST))>=128
        missing = binary_erosion(fg,iterations=2)&~seen
        diag = {"missing":int(missing.sum()),"no_usable_anchor_depth":int((missing & (dep<=0)).sum())}
        (root/"depth_diagnostic.json").write_text(json.dumps(diag,indent=2))
        plate_cases = [cases[i] for i in (0,1,4,5)]
        for view in ("0000",result["held"][0]):
            panels, masks = zip(*(render(path,cams[view],width=950) for _,path in plate_cases))
            yy,xx=np.where(np.logical_or.reduce(masks))
            box=np.s_[max(0,yy.min()-5):yy.max()+6,max(0,xx.min()-5):xx.max()+6]
            height,width=panels[0][box].shape[:2]
            plate=Image.new("RGB",(4*width+24,height+37),"white")
            draw=ImageDraw.Draw(plate)
            for i,(rgb,(title,_)) in enumerate(zip(panels,plate_cases)):
                x=i*(width+8)
                draw.text((x+2,2),title,font=font,fill="#183536")
                plate.paste(Image.fromarray(rgb[box]),(x,37))
            plate.save(root/f"matched_{view}.png")
    with (base/"all_views.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
