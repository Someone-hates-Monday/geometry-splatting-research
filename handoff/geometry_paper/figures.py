"""Rebuild the paper figures from archived comparisons. Run with Python and Matplotlib."""
from pathlib import Path
import csv
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

here = Path(__file__).resolve().parent
handoff = here.parent
archive = handoff / "evidence_receipts/unified_geometry_gs/output_compare/metrics"
out = here / "images"
out.mkdir(exist_ok=True)
fonts = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": next(f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts),
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.unicode_minus": False, "axes.edgecolor": "#657883"})
blue, orange, green = "#256585", "#AD5029", "#227A67"
scans = ["scan24", "scan105", "scan122"]

def read(name):
    return json.loads((archive / name).read_text(encoding="utf-8"))

def save(fig, name):
    fig.savefig(out / (name + ".png"), dpi=240, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)

def comparison(variant):
    return [read(f"{s}_{variant}.json")["delta_optimized_minus_baseline"] for s in scans]

import matplotlib.tri as tri
from matplotlib.patches import Ellipse
from PIL import Image
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({"axes.labelcolor":"#233D47","xtick.color":"#415A66","ytick.color":"#415A66","legend.frameon":False,"axes.titleweight":"bold","axes.titlelocation":"left","axes.titlesize":11,"figure.facecolor":"white","axes.facecolor":"white","grid.linewidth":.55})
def head(ax,title):
    ax.set_title(title,loc="left",pad=9,color="#183945")
fig,axs=plt.subplots(1,2,figsize=(8,2.55),layout="constrained")
for ax,cut in zip(axs,(False,True)):
    x=np.linspace(-2.6,2.6,320)
    y=-.10*x*x+.05*np.cos(2*x)
    ridge=y+.06+.72*np.exp(-((x-.1)/.55)**2)
    ax.fill_between(x,-1,y,color="#E3EFF1");ax.plot(x,y,color=blue,lw=2.2,label="参考表面")
    visible=(abs(x-.1)>.78) if cut else np.ones_like(x,dtype=bool)
    ax.plot(x,np.where(visible,ridge,np.nan),c=orange,lw=2,label="重建表面")
    ax.scatter(x[visible][::13],ridge[visible][::13],s=10,c=orange,zorder=3)
    if cut:
        point=np.array([.1,np.interp(.1,x,y)]); pts=np.c_[x[visible],ridge[visible]];end=pts[np.linalg.norm(pts-point,axis=1).argmin()]
        ax.annotate("",end,point,arrowprops=dict(arrowstyle="-|>",color="#202E35",lw=1.6)); ax.text(.05,.74,"缺口处 s2d 增大",ha="center",fontsize=10)
    else:
        point=np.array([.1,np.interp(.1,x,ridge)]); pts=np.c_[x,y];end=pts[np.linalg.norm(pts-point,axis=1).argmin()]
        ax.annotate("",end,point,arrowprops=dict(arrowstyle="-|>",color="#202E35",lw=1.6));ax.text(.64,.71,"d2s",color="#202E35")
    ax.set(xlim=(-2.65,2.65),ylim=(-.93,1.10),aspect="equal");ax.axis("off")
    head(ax,"B   移除偏离段后" if cut else "A   重建表面局部偏离");ax.legend(loc="lower center",ncol=2,fontsize=8)
save(fig,"distances")
fig,axs=plt.subplots(1,5,figsize=(8.6,2.35))
fig.subplots_adjust(left=.008,right=.992,bottom=.25,top=.79,wspace=.18)
xx,yy=np.meshgrid(np.linspace(-1,1,66),np.linspace(-1,1,66));field=yy-.32*np.cos(2.4*xx)
for k,(ax,title,caption) in enumerate(zip(axs,["多视角照片","拟合高斯","预测深度","积分距离场","提取网格"],["标定相机","多视角监督","射线中值","四体素截断","双向评价"])):
    ax.set(xlim=(-1,1),ylim=(-1,1),aspect="equal");ax.axis("off");head(ax,title)
    if k==0:
        for j in (2,1,0):
            f=handoff.parent/f"dtu/DTU/scan83/images/{j:04d}.png"
            if f.exists():
                with Image.open(f) as im:
                    im.thumbnail((220,170)); ax.imshow(im,extent=(-.98+.14*j,.61+.14*j,-.85+.15*j,.39+.15*j),aspect="auto")
    if k==1:
        rng=np.random.default_rng(7)
        for x in np.linspace(-.9,.9,10):
            for j in range(4):
                ax.add_patch(Ellipse((x+rng.uniform(-.12,.12),.44*np.cos(2.6*x)+rng.uniform(-.26,.18)),.49,.15,angle=-45*np.sin(2.6*x),facecolor=blue,edgecolor=green,alpha=.26))
    if k==2:
        h=np.sqrt(np.maximum(0,1-(xx/.78)**2-(yy/.90)**2)); ax.imshow(np.ma.masked_where(h==0,h+.2*xx),extent=(-1,1,-1,1),cmap="cividis",origin="lower")
    if k==3:
        ax.contourf(xx,yy,field,levels=np.linspace(-1.4,1.4,13),cmap="BrBG",extend="both");ax.contour(xx,yy,field,levels=[0],colors=["#152E38"],linewidths=2)
    if k==4:
        th=np.linspace(0,2*np.pi,22,endpoint=False);r=np.linspace(.15,.94,5);x=(r[:,None]*np.cos(th)).ravel();y=(r[:,None]*np.sin(th)).ravel()
        ax.tripcolor(x,.83*y,np.sqrt(np.maximum(0,1-x*x-y*y))+.3*x,cmap="GnBu",edgecolors="#678996",linewidth=.33)
    ax.text(.5,-.16,caption,transform=ax.transAxes,ha="center",color=blue)
    if k<4: ax.annotate("",(1.15,.50),(1,.50),xycoords="axes fraction",annotation_clip=False,arrowprops=dict(arrowstyle="-|>",color="#607682"))
fig.text(.31,.016,"训练分支：不透明度与深度边界消融",fontsize=8,ha="center",color=orange)
fig.text(.78,.016,"融合分支：冻结模型后调整截断带或深度掩码",fontsize=8,ha="center",color=orange)
save(fig,"pipeline")
fig,axes=plt.subplots(3,3,figsize=(8,5.7),gridspec_kw={"width_ratios":[1,1,.92]},layout="constrained")
for i,n in enumerate((83,63,55)):
    with Image.open(handoff/f"scan_comparison_20261117/scan{n}_same_view.png") as im:
        for j in [0,1]:
            ax=axes[i,j];ax.imshow(im.crop((j*1000+70,130,j*1000+860,797)));ax.axis("off")
            if i==0:head(ax,["基线网格","最终配方"][j])
    ax=axes[i,2];ax.axis("off");ax.text(.02,.8,f"scan{n}",weight="bold",fontsize=13,transform=ax.transAxes)
    ref=handoff/"defense_support_20261119/results"
    a,b=[json.loads((ref/m/f"scan{n}/results.json").read_text()) for m in ("ggs_baseline","ggs_pipeline")]
    for j,(key,title) in enumerate([("mean_d2s","d2s"),("mean_s2d","s2d"),("overall","overall")]):
        v=b[key]-a[key];ax.text(.03,.55-.20*j,title,transform=ax.transAxes);ax.text(.98,.55-.20*j,f"{v:+.5f}",ha="right",color=blue if v<0 else orange,transform=ax.transAxes)
save(fig,"mesh_plate")
variants=["baseline_vs_m1_ablate_01_occ_only","baseline_vs_m1_ablate_02_depth_occ_only","baseline_vs_m1_ablate_03_full","baseline_vs_m1_ablate_04_full_rank","baseline_vs_ggs_ablate_no_dn","no_dn_vs_ex_trunc4"]
values=[[r["overall"] for r in comparison(v)] for v in variants]
fig, axes=plt.subplots(1,2,figsize=(8,3.4),sharey=False,layout="constrained",gridspec_kw={"width_ratios":[1.65,1]})
for ax, data, labels in zip(axes,(values[:4],values[4:]),(["占据","深度边界","联合","联合＋排序"],["关闭法向项","截断 8→4"])):
    ax.axhline(0,color="#536775",lw=1)
    for j,(s,c,m) in enumerate(zip(scans,[blue,orange,green],["o","s","^"])):
        ax.scatter(np.arange(len(data))+.12*(j-1),np.array(data)[:,j],label=s,c=c,marker=m)
    ax.scatter(range(len(data)),np.mean(data,axis=1),marker="_",s=260,c="black",label="三场景均值")
    ax.set_xticks(range(len(data)),labels); ax.grid(axis="y",alpha=.18); ax.margins(x=.18)
head(axes[0],"A   训练边界项");head(axes[1],"B   训练与提取");axes[0].set_ylabel("总体误差变化（mm）");axes[0].legend(fontsize=8,ncol=4,loc="upper left",bbox_to_anchor=(0,-.18))
save(fig,"ablation")
g1,g2=read("g1_verdict.json"),read("g2_verdict.json")
fig,axes=plt.subplots(1,2,figsize=(8,3),layout="constrained")
for s,c,m in zip(scans,[blue,orange,green],["o","s","^"]):
    for ax,series,ref in [(axes[0],g1["table"][s],"0.9"),(axes[1],{k:r["overall"] for k,r in g2["table"][s]["rows"].items()},"4")]:
        keys=sorted(series,key=float)
        ax.plot([float(k) for k in keys],[series[k]-series[ref] for k in keys],marker=m,c=c,label=s)
for ax,label in zip(axes,["训练可信带阈值 τ","截断带宽（体素）"]):
    ax.axhline(0,c="gray",lw=.7);ax.set_xlabel(label);ax.grid(alpha=.16)
axes[0].set_ylabel("相对所选配置的误差变化（mm）");axes[1].legend(fontsize=8);head(axes[0],"A   训练可信带");head(axes[1],"B   冻结深度的截断范围")
save(fig,"sweep")
rows=[r for r in read("p5_fulldtu_verdict.json")["rows"] if r.get("delta_pipeline_minus_baseline") is not None]
rows.sort(key=lambda r:r["delta_pipeline_minus_baseline"])
fig,axes=plt.subplots(1,2,figsize=(8.2,3.9),layout="constrained")
ax=axes[0]
for j,r in enumerate(rows):
    v=r["delta_pipeline_minus_baseline"];ax.hlines(j,0,v,color=blue if v<0 else orange);ax.scatter(v,j,c=blue if v<0 else orange)
ax.set_yticks(range(len(rows)),[r["scan"] for r in rows]);ax.invert_yaxis();ax.axvline(0,c="gray",lw=.8);ax.set_xlabel("历史配方减基线，overall（mm）")
paired=next((handoff/"evidence_receipts/jia_20261117").rglob("paired_results_*.csv"))
with paired.open(encoding="utf-8-sig") as f: trust=list(csv.DictReader(f))
ax=axes[1]
for j,(k,c,m) in enumerate([("d2s",blue,"o"),("s2d",orange,"s"),("overall",green,"^")]):
    ax.scatter([float(r["delta_"+k]) for r in trust],np.arange(3)+(j-1)*.14,c=c,marker=m,label=k)
ax.set_yticks(range(3),[r["scan"] for r in trust]);ax.invert_yaxis();ax.axvline(0,c="gray",lw=.8);ax.set_xlabel("强掩码减冻结对照（mm）");ax.legend(fontsize=8)
head(axes[0],"A   十一组成对场景");head(axes[1],"B   冻结模型的筛选代价");save(fig,"geometry")
for s in ("83","63","55"):
    name=f"scan{s}_same_view.png"
    shutil.copyfile(handoff/"scan_comparison_20261117"/name,out/name)
for v,a in zip(variants,values): print(v,np.round(a,6),np.mean(a))
for k in ["psnr","ssim","l1"]:
    a=[r[k] for r in comparison(variants[4])];print(k,a,np.mean(a))
a=np.array([r["delta_pipeline_minus_baseline"] for r in rows])
print("median and leave-one-scene-out bounds",np.median(a),min((sum(a)-a)/10),max((sum(a)-a)/10))
