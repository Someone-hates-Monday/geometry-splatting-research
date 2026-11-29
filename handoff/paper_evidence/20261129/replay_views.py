"""Replay two archived scan55 solver branches on their original seven held-out RGBs."""
from pathlib import Path
import csv,json,sys,tempfile
import numpy as np
from PIL import Image
root=Path.cwd()
source=root/'research/evaluate_images.py'
saved=root/'research/experiments/factor_holdout55_v2'
out=Path(__file__).resolve().parent
rows=[]
with tempfile.TemporaryDirectory(prefix='geometry-views-') as temp:
    for arm in ('legacy64','factor64'):
        records=[]
        def capture(cam,pred,gt):
            diff=(pred-gt).abs()
            records.append((cam.image_name,diff.mean().item()))
            if cam.image_name!='0000':return
            for label,img in [('gt',gt), (arm,pred)]:
                a=img.detach().cpu().permute(1,2,0).numpy()
                Image.fromarray((a.clip(0,1)*255).round().astype('uint8')).save(out/f'rgb_{label}.png')
            np.save(out/f'abs_error_{arm}.npy',diff.mean(0).detach().cpu().numpy())
        code=source.read_text().replace('                mse =','                capture(cam,image,gt)\n                mse =')
        target=Path(temp)/f'{arm}.json'
        sys.argv=[str(source),'--model',str(saved/arm),'--split','test','--out',str(target)]
        exec(compile(code,str(source),'exec'),{'__name__':'__main__','__file__':str(source),'capture':capture})
        current=json.loads(target.read_text())
        original=json.loads((saved/f'images_{arm}_test.json').read_text())
        assert current['source_sha256']['point_cloud.ply']==original['source_sha256']['point_cloud.ply']
        for r,s,(camera,l1) in zip(current['rows'],original['rows'],records,strict=True):
            assert r['camera']==s['camera']==camera
            rows.append([arm,camera,l1,r['psnr_global_rgb_db'],r['ssim_repository'],r['psnr_global_rgb_db']-s['psnr_global_rgb_db']])
with (out/'test_rgb_replay.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['arm','camera','l1','psnr_global_rgb_db','ssim','psnr_minus_archive_db']);w.writerows(rows)
