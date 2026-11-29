"""Plot the replayed RGBs and per-pixel mean absolute channel errors."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
src=Path(__file__).resolve().parent
plt.rcParams['font.family']='Microsoft YaHei'
fig,axes=plt.subplots(1,5,figsize=(9,1.9),layout='constrained')
for ax,arm,title in zip(axes[:3],['gt','legacy64','factor64'],['真值照片','原反传','候选反传']):
    ax.imshow(Image.open(src/f'rgb_{arm}.png'));ax.set_title(title,fontsize=10);ax.axis('off')
for ax,arm,title in zip(axes[3:],['legacy64','factor64'],['原反传误差','候选反传误差']):
    heat=ax.imshow(np.load(src/f'abs_error_{arm}.npy'),vmin=0,vmax=.15,cmap='magma');ax.set_title(title,fontsize=10);ax.axis('off')
fig.colorbar(heat,ax=axes[-1],fraction=.05,pad=.04,ticks=[0,.15])
fig.savefig(src.parents[1]/'geometry_paper/images/holdout_replay.png',dpi=290,bbox_inches='tight')
