"""Compare narrow TSDF, regional TSDF, and multiview depth patches under an aligned alpha mask."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.ndimage import binary_erosion

from pilot_baseline_face_patch import MESHES, build_scene, cast, rays_for_view, save_comparison


def mesh_at(path):
    mesh = o3d.io.read_triangle_mesh(str(path))
    if not len(mesh.triangles):
        raise ValueError(path)
    return mesh


def append_depth_surface(mesh, anchor, neighbors, votes_required, silhouettes=(), adaptive_span=False):
    z, k, w2c = anchor["depth"], anchor["k"], anchor["w2c"]
    y, x = np.indices(z.shape)
    directions = np.stack([(x-k[2])/k[0], (y-k[3])/k[1], np.ones_like(z)], axis=-1)
    c2w = np.linalg.inv(w2c)
    direction = directions @ c2w[:3, :3].T
    origins = np.broadcast_to(c2w[:3, 3], direction.shape)
    rays = o3d.core.Tensor(np.concatenate([origins, direction], axis=2).astype("float32"))
    miss = ~np.isfinite(cast(build_scene(mesh), rays)[0])
    # Select complete pixel cells touching an uncovered sample. Adjacent cells share vertices.
    candidate = np.logical_or.reduce([miss[:-1,:-1],miss[1:,:-1],miss[:-1,1:],miss[1:,1:]])
    row, col = np.where(candidate)
    ids = (row*z.shape[1]+col)[:, None] + np.array([0, 1, z.shape[1]+1, z.shape[1]])
    depths = z.ravel()[ids]
    span = np.ptp(depths, axis=1)
    valid_depth = depths.min(axis=1)>0
    smooth = span<=.016
    if adaptive_span:
        # In a pinhole camera inverse depth is affine on a planar surface.
        test = np.flatnonzero(valid_depth & ~smooth & (span<=.064) & (row>=1) &
                              (col>=1) & (row+2<z.shape[0]) & (col+2<z.shape[1]))
        inv = 1/depths[test]
        gx = (inv[:,1]+inv[:,2]-inv[:,0]-inv[:,3])*.5
        gy = (inv[:,2]+inv[:,3]-inv[:,0]-inv[:,1])*.5
        votes = np.zeros(len(test),dtype=int)
        for dy in range(-1,3):
            for dx in range(-1,3):
                if dx in (0,1) and dy in (0,1):
                    continue
                predicted = inv.mean(axis=1)+(dx-.5)*gx+(dy-.5)*gy
                actual = z[row[test]+dy,col[test]+dx]
                votes += (actual>0) & (predicted>0) & (np.abs(1/np.maximum(predicted,1e-9)-actual)<=.006)
        smooth[test] = votes>=10
    ids = ids[valid_depth & smooth]
    if not len(ids):
        return mesh, 0
    pixel_ids, inverse = np.unique(ids, return_inverse=True)
    xyz = c2w[:3,3] + direction.reshape(-1,3)[pixel_ids]*z.ravel()[pixel_ids,None]
    agreements = np.zeros(len(xyz), dtype=int)
    occluded = np.zeros(len(xyz), dtype=int)
    free_space = np.zeros(len(xyz), dtype=int)
    for obs in neighbors if votes_required >= 0 else ():
        camera = xyz @ obs["w2c"][:3,:3].T + obs["w2c"][:3,3]
        ck, dep = obs["k"], obs["depth"]
        uv = np.rint(camera[:,:2] / camera[:,2,None] * ck[:2] + ck[2:]).astype(int)
        valid = ((uv>=0).all(axis=1) & (uv[:,0]<dep.shape[1]) &
                 (uv[:,1]<dep.shape[0]) & (camera[:,2]>0))
        sampled = dep[uv[valid,1],uv[valid,0]]
        agreements[valid] += (sampled>0) & (np.abs(sampled-camera[valid,2])<=.012)
        if votes_required == 0:
            occluded[valid] += (sampled>0) & (camera[valid,2]>sampled+.012)
            free_space[valid] += (sampled>0) & (camera[valid,2]<sampled-.012)
    cells = inverse.reshape(-1,4)
    reliable = agreements >= votes_required
    if votes_required == 0:
        reliable = (agreements>=1) | ((occluded>=2) & (free_space==0))
    for check, background in silhouettes:
        camera = xyz @ check["w2c"][:3,:3].T + check["w2c"][:3,3]
        k = check["k"]
        uv = np.rint(camera[:,:2] / camera[:,2,None] * k[:2] + k[2:]).astype(int)
        valid = ((camera[:,2]>0) & (uv>=0).all(axis=1) &
                 (uv[:,0]<background.shape[1]) & (uv[:,1]<background.shape[0]))
        reliable[valid] &= ~background[uv[valid,1],uv[valid,0]]
    cells = cells[reliable[cells].all(axis=1)]
    if not len(cells):
        return mesh, 0
    triangles = np.concatenate([cells[:,[0,2,1]],cells[:,[0,3,2]]])
    used, local = np.unique(triangles, return_inverse=True)
    patch = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(xyz[used]),
                                     o3d.utility.Vector3iVector(local.reshape(-1,3)))
    patch.vertex_colors = o3d.utility.Vector3dVector(anchor["rgb"].reshape(-1,3)[pixel_ids[used]]/255.)
    patch.compute_vertex_normals()
    return mesh + patch, len(triangles)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", required=True, type=int)
    parser.add_argument("--many", action="store_true", help="Use thirteen anchor views, same seven test cameras.")
    parser.add_argument("--occlusion", action="store_true",
                        help="Test an additional occlusion-aware variant with thirteen anchors.")
    parser.add_argument("--silhouette", action="store_true",
                        help="Veto patches projecting into confident background in any anchor.")
    parser.add_argument("--single-depth", action="store_true",
                        help="Ablate neighbor-depth corroboration while keeping the silhouette veto.")
    parser.add_argument("--adaptive-span", action="store_true",
                        help="Test larger depth changes on locally corroborated sloping surfaces.")
    args = parser.parse_args()
    name = f"scan{args.scan}"
    root = MESHES/"multiscene_gap_fusion_20261130"/name
    if args.single_depth or args.adaptive_span:
        args.silhouette = True
    if args.silhouette:
        args.occlusion = True
    if args.occlusion:
        args.many = True
    dest = root/("comparison_slope" if args.adaptive_span else "comparison_single" if args.single_depth else "comparison_silhouette" if args.silhouette else "comparison_occlusion"
                 if args.occlusion else "comparison_many" if args.many else "comparison")
    dest.mkdir(exist_ok=False)
    src = MESHES/"ggs_pipeline"/name
    source = root/("obs_many" if args.many else "obs")
    mapping = json.loads((source/"neighbors.json").read_text())
    obs = {}
    for path in sorted(source.glob("*.npz")):
        with np.load(path) as data:
            obs[path.stem] = dict(data)
    cameras = {c["img_name"]: c for c in json.loads((src/"cameras.json").read_text())}
    unused = sorted(set(cameras) - set(obs))
    checks = [unused[i] for i in np.linspace(0,len(unused)-1,3,dtype=int)]
    eval_anchors = list(mapping)
    if args.many:
        first = json.loads((root/"comparison/metrics.json").read_text())
        checks, eval_anchors = first["held"], first["anchors"]
        assert set(checks).isdisjoint(obs)
    paths = {"ggs": MESHES/"ggs_baseline"/name/"recon_post.ply",
             "narrow": src/"recon_post.ply",
             "rear": MESHES/"rear_layer_transfer_20261130"/name/"recon_post.ply",
             "regional8": root/"donors/recon_before_view_repair.ply",
             "wide": root/"donors/recon_post.ply"}
    costs = {}
    variants = [("narrow_depth2","narrow",2),("wide_depth2","wide",2),("wide_depth1","wide",1)]
    if args.many:
        variants.append(("narrow_depth1","narrow",1))
    if args.occlusion:
        variants = [("narrow_occlusion","narrow",0),("wide_occlusion","wide",0)]
    silhouettes = []
    if args.silhouette:
        if args.single_depth:
            variants = [("narrow_single","narrow",-1),("wide_single","wide",-1)]
        for view in mapping:
            height, width = obs[view]["depth"].shape
            with Image.open(MESHES.parents[1]/"dtu/DTU"/name/"images"/(view+".png")) as im:
                alpha = np.array(im.getchannel("A").resize((width,height),Image.Resampling.NEAREST))
            silhouettes.append((obs[view], binary_erosion(alpha<128,iterations=2)))
    for key, parent, votes in variants:
        mesh = mesh_at(paths[parent])
        start = perf_counter()
        counts = {}
        for anchor, near in mapping.items():
            mesh, counts[anchor] = append_depth_surface(mesh, obs[anchor], [obs[n] for n in near], votes, silhouettes,
                                                       adaptive_span=args.adaptive_span)
        costs[key] = {"seconds":perf_counter()-start,"added_triangles":sum(counts.values()),"views":counts}
        paths[key] = dest/(key+".ply")
        if not o3d.io.write_triangle_mesh(str(paths[key]),mesh):
            raise OSError(paths[key])
    metrics = {}
    for key, path in paths.items():
        scene = build_scene(mesh_at(path))
        metrics[key] = {}
        for view in [*eval_anchors,*checks]:
            cam = cameras[view]
            rays = rays_for_view(cam,width=1425)
            seen = np.isfinite(cast(scene,rays)[0])
            image_path = MESHES.parents[1]/"dtu/DTU"/name/"images"/(view+".png")
            with Image.open(image_path) as image:
                if "A" not in image.getbands():
                    raise ValueError(f"Missing alpha: {image_path}")
                alpha = np.array(image.getchannel("A").resize(seen.shape[::-1],Image.Resampling.NEAREST))>=128
            fg, bg = binary_erosion(alpha,iterations=2), binary_erosion(~alpha,iterations=2)
            metrics[key][view] = {"missing_fg":int((fg&~seen).sum()), "fg":int(fg.sum()),
                                  "filled_bg":int((bg&seen).sum()),"bg":int(bg.sum())}
    report = {"anchors":eval_anchors,"patch_views":list(mapping),"held":checks,"costs":costs,"metrics":metrics}
    (dest/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    comparison_key = "wide_single" if args.single_depth else "wide_occlusion" if args.occlusion else "wide_depth2"
    save_comparison([paths[k] for k in ("ggs","narrow",comparison_key)],cameras["0000"],
                    dest/"comparison.png",middle_label="四体素网格",final_label="宽带回填＋跨视角补面")


if __name__=="__main__":
    main()
