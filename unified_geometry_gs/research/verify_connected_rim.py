"""Verify the saved scan83 mesh and show the two new shared-edge strips."""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

from pilot_scan83_connected_rim import TARGETS, roi_rays, scene


def incidence(faces, seam):
    count = {tuple(sorted(edge)): 0 for edge in seam}
    face_ids = set()
    vertices = np.unique(seam)
    for index in np.flatnonzero(np.isin(faces,vertices).sum(axis=1)>=2):
        face = faces[index]
        for edge in zip(face,np.roll(face,-1)):
            key = tuple(sorted(edge))
            if key in count:
                count[key] += 1
                face_ids.add(int(index))
    return count,face_ids


def view(tree, rays, original_count):
    result=tree.cast_rays(rays)
    depth=result["t_hit"].numpy()
    ids=result["primitive_ids"].numpy()
    normals=result["primitive_normals"].numpy()
    visible=np.isfinite(depth)
    shade=np.clip(.35+.58*np.abs(normals @ np.array([.28,.45,.848])),0,1)
    rgb=np.full((*depth.shape,3),[23,32,43],dtype=np.uint8)
    rgb[visible]=(shade[visible,None]*np.array([187,205,218])).astype(np.uint8)
    new=visible & (ids>=original_count)
    rgb[new]=(shade[new,None]*np.array([85,239,156])).astype(np.uint8)
    return rgb,ids,visible


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("input","cameras","result"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    before=o3d.io.read_triangle_mesh(str(args.input))
    after=o3d.io.read_triangle_mesh(str(args.result/"connected_rim.ply"))
    old_v,old_f=np.asarray(before.vertices),np.asarray(before.triangles)
    new_v,new_f=np.asarray(after.vertices),np.asarray(after.triangles)
    assert np.array_equal(new_v[:len(old_v)],old_v)
    assert np.array_equal(new_f[:len(old_f)],old_f)
    camera=next(c for c in json.loads(args.cameras.read_text()) if c["img_name"]=="0000")
    receipt=json.loads((args.result/"receipt.json").read_text())
    a,b=scene(old_v,old_f),scene(new_v,new_f)
    sheet=Image.new("RGB",(880,740),"#14202b")
    draw=ImageDraw.Draw(sheet)
    draw.text((20,16),"SCAN83 / CAMERA 0000     GRAY: ORIGINAL SURFACE  |  GREEN: CONNECTED NEW FACES",fill="white")
    results=[]
    start=len(old_f)
    for row,item in enumerate(receipt["targets"]):
        target=item["target"]
        if item["status"]!="connected_extension":
            continue
        end=start+item["new_faces"]
        arc=item["rim_vertex_ids"]
        seam=list(zip(arc[:-1],arc[1:]))
        old_edges,_=incidence(old_f,seam)
        patch_edges,_=incidence(new_f[start:end],seam)
        final_edges,_=incidence(new_f,seam)
        assert set(old_edges.values())=={1}
        assert set(patch_edges.values())=={1}
        assert set(final_edges.values())=={2}
        local=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(new_v),
                                       o3d.utility.Vector3iVector(new_f[start:end]))
        _,count,_=local.cluster_connected_triangles()
        assert list(count)==[item["new_faces"]]
        center=np.asarray(TARGETS[target])
        tests={}
        for width in (2850,3325,3800):
            rays,xy,_=roi_rays(camera,center,12,width)
            first,ids0,visible0=view(a,rays,len(old_f))
            second,ids,visible=view(b,rays,len(old_f))
            y,x=np.unravel_index(np.argmin(np.sum((xy-center*(width/950))**2,axis=-1)),visible.shape)
            tests[str(width)]={"before_hit":bool(visible0[y,x]),
                               "after_hits_this_patch":bool(visible[y,x] and start<=ids[y,x]<end)}
            if width==3800:
                for col,(name,rgb) in enumerate((("BEFORE",first),("AFTER",second))):
                    im=Image.fromarray(rgb).resize((400,300),Image.Resampling.NEAREST)
                    left,top=25+col*430,68+row*342
                    sheet.paste(im,(left,top))
                    draw.text((left,top-20),f"{target.upper()}  /  {name}",fill="white")
                    px,py=left+round(x*400/visible.shape[1]),top+round(y*300/visible.shape[0])
                    draw.ellipse((px-9,py-9,px+9,py+9),outline="white",width=2)
        assert not tests["2850"]["before_hit"] and tests["2850"]["after_hits_this_patch"]
        results.append({"target":target,"shared_edges_with_exactly_two_incident_faces":len(seam),
                        "new_patch_edge_connected_components":len(count),"target_center":tests})
        start=end
    sheet.save(args.result/"target_coverage.png")
    verified={"unchanged_original_vertices_and_faces":True,"targets":results}
    (args.result/"mesh_verification.json").write_text(json.dumps(verified,indent=2)+"\n")
    print(json.dumps(verified,indent=2))


if __name__=="__main__":
    main()
