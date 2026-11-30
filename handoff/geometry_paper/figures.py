"""Rebuild the paper figures from archived comparisons. Run with Python and Matplotlib."""
from pathlib import Path
import csv
import json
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
blue, orange = "#125D58", "#A24C36"
ink = "#183536"
scans = ["scan24", "scan105", "scan122"]

def read(name):
    return json.loads((archive / name).read_text(encoding="utf-8"))

def save(fig, name):
    fig.savefig(out / (name + ".png"), dpi=240, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)

def comparison(variant):
    return [read(f"{s}_{variant}.json")["delta_optimized_minus_baseline"] for s in scans]

from matplotlib.patches import Rectangle
from PIL import Image
from matplotlib.lines import Line2D
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
plt.rcParams.update({"axes.labelcolor":"#233D47","xtick.color":"#415A66","ytick.color":"#415A66","legend.frameon":False,"axes.titleweight":"bold","axes.titlelocation":"left","axes.titlesize":11,"figure.facecolor":"white","axes.facecolor":"white","grid.linewidth":.55})
def head(ax,title):
    ax.set_title(title,loc="left",pad=9,color="#183945")
def plot_distances():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.32), layout="constrained")
    x = np.linspace(-2.6, 2.6, 520)
    reference = -.055 * x**2
    reconstruction = reference + .12 + .79 * np.exp(-(x / .63)**2)
    arrow = dict(arrowstyle="-|>", color=ink, lw=2, mutation_scale=13)
    for ax, cut, title in zip(axes, [False, True], ["a  局部偏离", "b  删除偏离段后"]):
        visible = np.abs(x) >= .86 if cut else np.ones(x.shape, dtype=bool)
        ax.plot(x, reference, color=blue, linewidth=3.1)
        ax.plot(x, np.where(visible, reconstruction, np.nan), color=orange, linewidth=3.1)
        if cut:
            start = np.array([.18, np.interp(.18, x, reference)])
            candidates = np.column_stack([x[visible], reconstruction[visible]])
            label, label_position = "s2d", (.58, .56)
        else:
            start = np.array([0, np.interp(0, x, reconstruction)])
            candidates = np.column_stack([x, reference])
            label, label_position = "d2s", (.16, .50)
        end = candidates[np.argmin(np.linalg.norm(candidates - start, axis=1))]
        ax.annotate("", end, start, arrowprops=arrow)
        ax.scatter(*start, color=ink, s=18, zorder=4)
        ax.text(*label_position, label, color=ink, weight="bold", fontsize=11)
        ax.set(xlim=(-2.71, 2.71), ylim=(-.49, 1.17))
        ax.axis("off")
        head(ax, title)
    fig.legend([Line2D([], [], color=blue, lw=3), Line2D([], [], color=orange, lw=3)],
               ["参考表面", "重建表面"], loc="outside lower center", ncol=2)
    save(fig, "distances")


def draw_mesh_row(axes, scan):
    source = handoff / f"scan_comparison_20261117/scan{scan}_same_view.png"
    with Image.open(source) as image:
        for col, ax in enumerate(axes):
            ax.imshow(image.crop((col * 1000 + 70, 130, col * 1000 + 860, 797)))
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(ink)
                spine.set_linewidth(.8)


def plot_mesh_plates():
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 5.95), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, .79]})
    ref = handoff / "defense_support_20261119/results"
    for row, scan in enumerate((83, 63, 55)):
        draw_mesh_row(axes[row, :2], scan)
        ax = axes[row, 2]
        ax.axis("off")
        ax.text(.02, .83, f"scan{scan}", weight="bold", fontsize=12, color=ink, transform=ax.transAxes)
        ax.plot([.02, .98], [.76, .76], transform=ax.transAxes, color=ink, linewidth=1.2)
        baseline, method = [json.loads((ref / name / f"scan{scan}/results.json").read_text())
                            for name in ("ggs_baseline", "ggs_pipeline")]
        for i, (key, label) in enumerate([("mean_d2s", "d2s"), ("mean_s2d", "s2d"), ("overall", "overall")]):
            delta = method[key] - baseline[key]
            y = .59 - .19 * i
            ax.text(.02, y, label, color=ink, transform=ax.transAxes)
            ax.text(.98, y, f"{delta:+.5f}", ha="right", weight="bold",
                    color=blue if delta < 0 else orange, transform=ax.transAxes)
    for ax, label in zip(axes[0], ["GGS 基线", "窄带融合 GGS", "配对差值（mm）"]):
        head(ax, label)
    save(fig, "mesh_plate")

    for scan in (83, 55):
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.68), layout="constrained")
        draw_mesh_row(axes, scan)
        for ax, label in zip(axes, ["GGS 基线", "窄带融合 GGS"]):
            head(ax, label)
        save(fig, f"scan{scan}_plate")


def plot_holdout():
    source = handoff / "paper_evidence/20261129"
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 3.9), layout="constrained")
    for ax, arm, label in zip(axes[0], ["gt", "legacy64", "factor64"],
                              ["真值照片", "原反传", "候选反传"]):
        with Image.open(source / f"rgb_{arm}.png") as image:
            ax.imshow(image)
        head(ax, label)
        ax.axis("off")
    cmap = LinearSegmentedColormap.from_list("rgb_error", ["#FFF4CF", "#E76C32", "#641C28"])
    for ax, arm, label in zip(axes[1, 1:], ["legacy64", "factor64"], ["原反传误差", "候选反传误差"]):
        heat = ax.imshow(np.load(source / f"abs_error_{arm}.npy"),
                         vmin=0, vmax=.15, cmap=cmap, interpolation="nearest")
        head(ax, label)
        ax.axis("off")
    ax = axes[1, 0]
    ax.axis("off")
    ax.text(.08, .60, "RGB 绝对误差", color=ink, fontsize=11, weight="bold", transform=ax.transAxes)
    cax = ax.inset_axes([.08, .38, .80, .12])
    fig.colorbar(heat, cax=cax, orientation="horizontal", ticks=[0, .05, .10, .15])
    save(fig, "holdout_replay")


variants=["baseline_vs_m1_ablate_01_occ_only","baseline_vs_m1_ablate_02_depth_occ_only","baseline_vs_m1_ablate_03_full","baseline_vs_m1_ablate_04_full_rank","baseline_vs_ggs_ablate_no_dn","no_dn_vs_ex_trunc4"]
values=[[r["overall"] for r in comparison(v)] for v in variants]
def plot_ablation():
    labels = ["占据", "深度边界", "两项联合", "联合＋排序", "关闭深度法向项", "截断 8 → 4"]
    matrix = np.asarray(values) * 1000
    matrix = np.column_stack([matrix, matrix.mean(axis=1)])
    fig, ax = plt.subplots(figsize=(7.4, 2.65))
    fig.subplots_adjust(left=.28, right=.985, top=.79, bottom=.055)
    ax.set(xlim=(0, 4), ylim=(6, 0))
    ax.axis("off")
    ax.text(0, -1.01, "总体误差变化（μm）", color=ink, weight="bold", fontsize=11)
    for col, name in enumerate([*scans, "三场景均值"]):
        ax.text(col + .5, -.32, name, ha="center", va="center", color=ink, fontsize=10)
    for (row, col), delta in np.ndenumerate(matrix):
        ax.add_patch(Rectangle((col + .018, row + .045), .964, .91,
                               facecolor=blue if delta < 0 else orange, edgecolor="none"))
        ax.text(col + .5, row + .5, f"{delta:+.2f}", ha="center", va="center",
                color="white", fontsize=10.5, weight="bold" if col == 3 else "normal")
    for row, label in enumerate(labels):
        ax.text(-.095, row + .5, label, ha="right", va="center", color=ink, fontsize=10.5)
    ax.axhline(4, color=ink, linewidth=.8)
    save(fig, "ablation")

def plot_sensitivity():
    threshold = read("g1_verdict.json")["table"]
    bandwidth = read("g2_verdict.json")["table"]
    configs = [
        (threshold, "0.9", "a  训练匹配阈值", ["0.3", "0.5", "0.9", "1.2"]),
        (bandwidth, "4", "b  截断距离（体素）", ["2", "4", "6", "8", "12"]),
    ]
    matrices = []
    for table, reference, _, keys in configs:
        values = []
        for scan in scans:
            series = table[scan]
            if "rows" in series:
                series = {key: row["overall"] for key, row in series["rows"].items()}
            values.append([series[key] - series[reference] for key in keys])
        matrices.append(np.array(values))

    teal, rust = blue, orange
    palette = ListedColormap([teal, "#58ABA0", "#A8DFD1", "#FFFFFF",
                              "#FFD3BB", "#E88B67", rust])
    levels = [-.08, -.04, -.015, -.0000001, .0000001, .015, .04, .08]
    norm = BoundaryNorm(levels, palette.N, clip=True)
    fig = plt.figure(figsize=(7.4, 2.55), facecolor="white")
    grid = fig.add_gridspec(1, 2, width_ratios=[4, 5], left=.128, right=.986,
                           bottom=.33, top=.73, wspace=.19)
    for index, ((_, reference, title, keys), matrix) in enumerate(zip(configs, matrices)):
        ax = fig.add_subplot(grid[index])
        ax.imshow(matrix, cmap=palette, norm=norm, aspect="auto")
        ax.set_xticks(range(len(keys)), keys, fontsize=10.5)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(scans)), scans if index == 0 else [""] * len(scans),
                      fontsize=10.5)
        ax.tick_params(length=0, pad=7, labelcolor=ink)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for x in np.arange(.5, len(keys)-.5):
            ax.axvline(x, color="white", lw=2)
        for y in np.arange(.5, len(scans)-.5):
            ax.axhline(y, color="white", lw=2)
        for (row, col), delta in np.ndenumerate(matrix):
            label = "0" if keys[col] == reference else f"{delta * 1000:+.1f}"
            ax.text(col, row, label, ha="center", va="center", fontsize=11.5,
                    weight="bold", color="white" if abs(delta) >= .04 else ink)
        ax.add_patch(Rectangle((keys.index(reference)-.48, -.49), .96, len(scans)-.02,
                               fill=False, edgecolor=ink, linewidth=2.2))
        position = ax.get_position()
        fig.text(position.x0, .929, title, color=ink, fontsize=12, weight="bold")
        fig.add_artist(Line2D([position.x0, position.x1], [.885, .885],
                             transform=fig.transFigure, color=teal, linewidth=2))
    cax = fig.add_axes([.478, .165, .360, .044])
    colorbar = fig.colorbar(fig.axes[0].images[0], cax=cax,
                            orientation="horizontal", spacing="proportional", ticks=[-.08, 0, .08])
    colorbar.ax.set_xticklabels(["−80", "0", "+80"])
    colorbar.ax.tick_params(length=0, pad=2, labelsize=8.5, labelcolor=ink)
    colorbar.outline.set_visible(False)
    fig.text(.128, .16, "总体误差变化（μm）", color=ink, fontsize=10.5, weight="bold")
    fig.text(.464, .156, "改善", color=teal, fontsize=9.5, ha="right")
    fig.text(.852, .156, "退化", color=rust, fontsize=9.5)
    fig.savefig(out / "sweep.png", dpi=320)
    plt.close(fig)

plot_ablation()
plot_sensitivity()
rows=[r for r in read("p5_fulldtu_verdict.json")["rows"] if r.get("delta_pipeline_minus_baseline") is not None]
rows.sort(key=lambda r:r["delta_pipeline_minus_baseline"])
def plot_trust_mask():
    paired = next((handoff / "evidence_receipts/jia_20261117").rglob(
        "paired_results_20261117_154810.csv"))
    with paired.open(encoding="utf-8-sig", newline="") as f:
        trust = list(csv.DictReader(f))

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=.125, right=.99, top=.78, bottom=.28, wspace=.18)
    positions = np.arange(len(trust))
    for ax, (key, label) in zip(axes, [("d2s", "精度 d2s"), ("s2d", "覆盖 s2d"),
                                      ("overall", "总体 overall")]):
        deltas = [float(row["delta_" + key]) * 1000 for row in trust]
        ax.barh(positions, deltas, height=.56,
                color=[blue if delta < 0 else orange for delta in deltas], zorder=3)
        ax.axvline(0, color=ink, linewidth=1, zorder=4)
        for row, delta in enumerate(deltas):
            offset = -2 if delta < 0 else 2
            ax.text(delta + offset, row, f"{delta:+.1f}", va="center",
                    ha="right" if delta < 0 else "left", color=ink, fontsize=9)
        ax.set(ylim=(2.5, -.5), xlim=(-58, 62), xticks=[-40, 0, 40])
        ax.set_yticks(positions, [row["scan"] for row in trust])
        ax.set_title(label, color=ink, fontsize=11, loc="center")
        ax.tick_params(axis="both", length=0, labelcolor=ink)
        ax.grid(axis="x", color="#D7E4E0", linewidth=.8)
        ax.spines[["left", "bottom"]].set_visible(False)
    fig.text(.55, .04, "强掩码减常规融合（μm）", color=ink, ha="center", fontsize=10)
    save(fig, "trust_delta")


plot_trust_mask()
plot_distances()
plot_mesh_plates()
plot_holdout()
for v,a in zip(variants,values): print(v,np.round(a,6),np.mean(a))
for k in ["psnr","ssim","l1"]:
    a=[r[k] for r in comparison(variants[4])];print(k,a,np.mean(a))
a=np.array([r["delta_pipeline_minus_baseline"] for r in rows])
print("median and leave-one-scene-out bounds",np.median(a),min((sum(a)-a)/10),max((sum(a)-a)/10))
