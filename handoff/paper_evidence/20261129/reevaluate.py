"""Re-evaluate the original aligned meshes, retaining only metrics and hashes in the handoff."""
from pathlib import Path
import csv, hashlib, json, os, subprocess, sys, tempfile
here=Path(__file__).resolve().parent
dtu=Path("dtu_eval/Offical_DTU_Dataset").resolve()
for scan in (55,63,83):
    for method in ("ggs_baseline","ggs_pipeline"):
        model=Path("output_compare")/method/f"scan{scan}"
        mesh=model/"recon_aligned.ply"
        digest=hashlib.sha256(mesh.read_bytes()).hexdigest()
        for seed in (0,1,2):
            outfile=here/f"reeval_{scan}_{method}_{seed}.json"
            if outfile.exists():
                got=json.loads(outfile.read_text())
                assert got["sha256"]==digest and got["eval_seed"]==seed
                continue
            with tempfile.TemporaryDirectory() as tmp:
                cmd=[sys.executable,"dtu_eval/eval.py","--data",str(mesh),"--mode","mesh","--scan",str(scan),"--seed",str(seed),"--dataset_dir",str(dtu),"--vis_out_dir",tmp]
                with outfile.with_suffix(".log").open("w") as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
                result=json.loads((Path(tmp)/"results.json").read_text())
                assert result["eval_seed"]==seed
                result.update(scan=scan,method=method,sha256=digest,command=cmd)
                outfile.write_text(json.dumps(result,indent=2))
                print(scan,method,seed,result["overall"],flush=True)
