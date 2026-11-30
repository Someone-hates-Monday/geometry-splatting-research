"""Fill residual depth-mesh gaps from a silhouette visual hull, with a distance cap."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from pilot_baseline_face_patch import MESHES, build_scene, cast, rays_for_view, render, save_comparison
from pilot_multiscene_gap_fusion import mesh_at


def alpha(name, view, size):
    with Image.open(MESHES.parents[1]/"dtu/DTU"/name/"images"/(view+".png")) as im:
        return np.array(im.getchannel("A").resize(size,Image.Resampling.NEAREST))>=128


def reference_plate(name, view, cam, paths, output):
    panels, masks = zip(*(render(path, cam, width=950) for path in paths))
    height,width=panels[0].shape[:2]
    with Image.open(MESHES.parents[1]/"dtu/DTU"/name/"images"/(view+".png")) as im:
        photo=im.convert("RGBA").resize((width,height),Image.Resampling.LANCZOS)
    canvas=Image.new("RGB",photo.size,(250,250,250))
    canvas.paste(photo,mask=photo.getchannel("A"))
    y,x=np.where(np.logical_or.reduce([*masks,np.asarray(photo.getchannel("A"))>127]))
    crop=np.s_[max(0,y.min()-8):y.max()+9,max(0,x.min()-8):x.max()+9]
    rgb=[np.asarray(canvas)[crop],*(p[crop] for p in panels)]
    h,w=rgb[0].shape[:2]
    plate=Image.new("RGB",(4*w+36,h+48),"white")
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",24)
    for i,(img,title) in enumerate(zip(rgb,("输入照片","GGS 基线","多视角深度补面","追加轮廓外壳补片"))):
        u=i*(w+12)
        ImageDraw.Draw(plate).text((u+3,6),title,font=font,fill="#183536")
        plate.paste(Image.fromarray(img),(u,48))
    plate.save(output)


def hull_grid(points, observations):
    low, high = np.quantile(points,[.0005,.9995],axis=0)
    low, high = low-.035, high+.035
    h = max(.004, (high-low).max()/220)
    shape = np.ceil((high-low)/h).astype(int)+1
    field = np.full(shape,-.02,dtype=np.float32)
    for i in range(0,shape[0],8):
        ijk = np.indices((min(8,shape[0]-i),*shape[1:])).reshape(3,-1).T
        ijk[:,0] += i
        xyz = low+ijk*h
        value = np.full(len(xyz),.02)
        visible = np.zeros(len(xyz),dtype=int)
        for w2c,k,sdf in observations:
            p = xyz @ w2c[:3,:3].T + w2c[:3,3]
            uv = np.rint(p[:,:2]/p[:,2,None]*k[:2]+k[2:]).astype(int)
            ok=(p[:,2]>0)&(uv>=0).all(axis=1)&(uv[:,0]<sdf.shape[1])&(uv[:,1]<sdf.shape[0])
            value[ok]=np.minimum(value[ok],sdf[uv[ok,1],uv[ok,0]]*p[ok,2]/k[0])
            visible[ok]+=1
        field[tuple(ijk.T)]=np.where(visible>=3,value,-.02)
    verts,faces,_,_=marching_cubes(field,level=0,allow_degenerate=False)
    interior=((verts>1)&(verts<shape-2)).all(axis=1)
    faces=faces[interior[faces].all(axis=1)]
    return low+verts*h, faces, h


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan",type=int,required=True)
    parser.add_argument("--all-source-masks",action="store_true",
                        help="Carve with every cached non-check camera; still add faces from thirteen anchors.")
    args=parser.parse_args()
    name=f"scan{args.scan}"
    root=MESHES/"multiscene_gap_fusion_20261130"/name
    out=root/("comparison_shell_many" if args.all_source_masks else "comparison_shell")
    out.mkdir(exist_ok=False)
    parent=root/"comparison_single/narrow_single.ply"
    mesh=mesh_at(parent)
    cam_list=json.loads((MESHES/"ggs_pipeline"/name/"cameras.json").read_text())
    cams={c["img_name"]:c for c in cam_list}
    setup=json.loads((root/"comparison_single/metrics.json").read_text())
    observations=[]
    start=perf_counter()
    hull_views=sorted(p.stem for p in (root/"obs_many").glob("*.npz")) if args.all_source_masks else setup["patch_views"]
    assert set(hull_views).isdisjoint(setup["held"])
    for view in hull_views:
        with np.load(root/"obs_many"/(view+".npz")) as obs:
            mask=alpha(name,view,obs["depth"].shape[::-1])
            observations.append((obs["w2c"],obs["k"],distance_transform_edt(mask)-distance_transform_edt(~mask)))
    vertices,faces,h=hull_grid(np.asarray(mesh.vertices),observations)
    candidate=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(faces))
    current,hull=build_scene(mesh),build_scene(candidate)
    selected=set()
    for view in setup["patch_views"]:
        rays=rays_for_view(cams[view],width=950)
        old,_=cast(current,rays)
        hit,ids=cast(hull,rays)
        fg=alpha(name,view,hit.shape[::-1])
        selected.update(np.unique(ids[fg & ~np.isfinite(old) & np.isfinite(hit)]).tolist())
    triangles=faces[sorted(selected)]
    coords=vertices[triangles]
    tree=cKDTree(np.asarray(mesh.vertices))
    dist,nearest=tree.query(vertices)
    distance=dist[triangles].max(axis=1)
    colors=np.asarray(mesh.vertex_colors)[nearest]
    prep=perf_counter()-start
    stats={}
    for key,cap in (("shell_near",.025),("shell_loose",.080)):
        ids,local=np.unique(triangles[distance<=cap],return_inverse=True)
        patch=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices[ids]),
                                       o3d.utility.Vector3iVector(local.reshape(-1,3)))
        patch.vertex_colors=o3d.utility.Vector3dVector(colors[ids])
        patch.compute_vertex_normals()
        result=mesh+patch
        path=out/(key+".ply")
        if not o3d.io.write_triangle_mesh(str(path),result):
            raise OSError(path)
        result_scene=build_scene(result)
        by_view={}
        for view in setup["anchors"]+setup["held"]:
            depth,_=cast(result_scene,rays_for_view(cams[view],width=1425))
            seen=np.isfinite(depth)
            mask=alpha(name,view,seen.shape[::-1])
            fg=binary_erosion(mask,iterations=2)
            bg=binary_erosion(~mask,iterations=2)
            from scipy.ndimage import label
            missing=fg&~seen
            components,n=label(missing,structure=np.ones((3,3),int))
            by_view[view]={"missing_fg":int(missing.sum()),"fg":int(fg.sum()),
                           "filled_bg":int((bg&seen).sum()),"bg":int(bg.sum()),
                           "largest":int(np.bincount(components.ravel())[1:].max()) if n else 0}
        stats[key]={"cap":cap,"added_faces":len(patch.triangles),"views":by_view}
    (out/"metrics.json").write_text(json.dumps({"methods":stats,"hull_views":hull_views,
                                               "hull_and_selection_seconds":prep,"spacing":h},indent=2))
    save_comparison([MESHES/"ggs_baseline"/name/"recon_post.ply",parent,out/"shell_loose.ply"],
                    cams["0000"],out/"comparison.png",middle_label="多视角深度补面",final_label="追加轮廓外壳补片")
    reference_plate(name,"0000",cams["0000"],[MESHES/"ggs_baseline"/name/"recon_post.ply",
                    parent,out/"shell_loose.ply"],out/"photo_comparison.png")


if __name__=="__main__":
    main()
