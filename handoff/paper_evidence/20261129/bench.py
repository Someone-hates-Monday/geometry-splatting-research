"""WSL: run from unified_geometry_gs with its uggs interpreter. New outputs only."""
from pathlib import Path
import csv, hashlib, json, os, subprocess, sys, tempfile, time
root=Path.cwd()
report=Path(__file__).resolve().parent
source=root/'mesh_extract.py'
if sys.argv[1:] and sys.argv[1]=='worker':
    sys.path.insert(0,str(root))
    code=source.read_text()
    args=sys.argv[2:]
    sys.argv=[str(source),*args]
    marks={"start":time.perf_counter()}
    def mark(name):
        import torch
        torch.cuda.synchronize()
        marks[name]=time.perf_counter()
    for target,name in [('    depth_list = []','load'),('    torch.cuda.empty_cache()','render'),('    mesh = vbg.extract_triangle_mesh()','fuse'),('    print("done!")','mesh_io')]:
        assert code.count(target)==1
        code=code.replace(target,f'    mark("{name}")\n'+target)
    exec(compile(code,str(source),'exec'),{'__name__':'__main__','__file__':str(source),'mark':mark})
    import torch, open3d
    sys.stdout=sys.__stdout__
    print("PROFILE",json.dumps(dict(times=marks,torch_peak=torch.cuda.max_memory_allocated(),torch=str(torch.__version__),cuda=torch.version.cuda,open3d=open3d.__version__,gpu=torch.cuda.get_device_name())))
    sys.exit()
if (report/'runtime_raw.csv').exists():
    raise SystemExit("Choose a fresh output directory before starting a new benchmark.")
with tempfile.TemporaryDirectory(prefix="geometry-bench-") as tmp:
    for scene in (24,105,122):
        model=root/f'output_compare/ggs_trust_rebuild_20261116/scan{scene}/model'
        identity={str(p.relative_to(model)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(p.read_bytes()).hexdigest() for p in [model/'point_cloud/iteration_30000/point_cloud.ply',model/'cameras.json',model/'cfg_args']}
        (report/f'identity_{scene}.json').write_text(json.dumps(identity,indent=2))
        for i,m in enumerate([8,4,8,4,4,8,8,4]):
            dest=Path(tmp)/f'{scene}_{i}'
            cmd=[sys.executable,__file__,'worker','-m',str(model),'--iteration','30000','--write_dir',str(dest),'--trunc_voxel_multiplier',str(m),'--quiet']
            start=time.perf_counter()
            log=report/f'bench_{scene}_{i}.log'
            with log.open('w') as f: subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
            elapsed=time.perf_counter()-start
            result=json.loads(log.read_text().split('PROFILE ')[-1])
            times=result.pop('times');names=list(times)
            mesh=dest/'recon_post.ply'
            with mesh.open('rb') as f: header=f.read(2048).split(b'end_header')[0].decode().splitlines()
            row=dict(scan=scene,rep=i,warmup=int(i<2),m=m,wall_s=elapsed,**{b+'_s':times[b]-times[a] for a,b in zip(names,names[1:])},**result,vertices=int(next(l for l in header if l.startswith('element vertex')).split()[-1]),faces=int(next(l for l in header if l.startswith('element face')).split()[-1]),bytes=mesh.stat().st_size)
            path=report/'runtime_raw.csv'
            with path.open('a',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=row); 
                if f.tell()==0:writer.writeheader()
                writer.writerow(row)
            print(scene,i,m,round(elapsed,2),flush=True)

