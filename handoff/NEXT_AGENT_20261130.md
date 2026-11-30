# 给下一个 agent（2026-11-30）

先读这一份，再改论文或补洞实验。人类已要求结束新的大缺口补面，并用已有结果包装论文。

## 论文现在采用什么

正文在 `handoff/geometry_paper/main.tex`。默认输出仍是四体素主网格。展示图必须是最终网格，不是定向补片。证据只来自 `handoff/SCAN83_MESH_BLOCKS_AND_RESIDUAL_GAPS_20261130.md`，种子 0。

定向补片（八体素后再加十二体素）是中间网格：脸部透空 207/779 降到 17/29，overall 从 0.957235 升到 1.001214 mm。整块缝合不进入展示网格。其后三步都要写进正文：

| 阶段 | 这一步记下的变化 | overall（mm） |
|---|---|---:|
| 加封闭微孔 | 82 个三角面；950 像素宽透空 17→8，1900 为 29→24 | 1.001024 |
| 加鼻缘后层 | 256 个三角面；1900 像素宽鼻部基线支持透空 10→0，封闭透空 31→0 | 1.000963 |
| 补最后两处 | 64 个三角面；封闭透空 950/2375/2850 由 3/8/3 降为 0，3325 由 32 降为 6 | 1.001048 |

最后一行的 d2s / s2d 为 0.714434 / 1.287662 mm，来自 `nose_last_two/eval/vis/results.json`。原有前景鼻部深度变化不超过四分之一体素。补片未与主体焊接。

图是 `handoff/geometry_paper/images/scan83_final_patch.png`，从 `unified_geometry_gs/output_compare/scan83_mesh_blocks_20261130/nose_last_two/nose_comparison.png` 去掉中间的「上版鼻缘补片」，只留「GGS 基线」和「补最后两处」。

## 不要继续、也不要写进正文

下列试验已停止。记录可以留在交接里，不要再跑下一档，也不要把它们写成论文方法：

- 整块缝合不进入展示网格。封闭微孔、鼻缘后层和最后两处已经写入正文，图只用最后一步
- 基线借面、scan24 小环平面补片、拓扑短环、沿边缝合
- scan37、40、55 的多方向补面、轮廓排除、轮廓外壳，以及未做完的放宽邻视角深度
- 那一轮的检查相机 0002、0025、0045 是开发时看过的视角，不能当成独立留出结论

正面大缺口还在，而且多数位置已有模型深度。少算露空不等于把真实开口封住，也不等于几何更好。

## 写作和绘图工具

本机技能不随仓库分发。不要复制个人认证、API key 或整个用户配置。路径只说明这一台机器上一次能找到它们的位置。

| 用途 | 位置 |
|---|---|
| 改论文正文、核对证据和不确定处 | `C:\Users\Someone\.codex\skills\scientific-writing\SKILL.md` |
| 改统计图、色标、多面板和导出 | `C:\Users\Someone\.codex\skills\scientific-visualization\SKILL.md` |
| 已在 `unified_geometry_gs/research/README.md` 登记的技能 | `jupyter-notebook`、`sympy`、`scientific-critical-thinking`、`hypothesis-generation`、`statistical-analysis`、`literature-review` |

后六项来自 K-Dense-AI/scientific-agent-skills，固定 SHA `92ace75ac21efe19a620434e0ca4e356081fe807`。`scientific-writing` 在本机技能目录里，但没有写进 2026-10-12 那份「已安装」清单；改稿时读取它。`scientific-visualization` 已在那份清单中。

论文实际使用的程序：

- 正文：`handoff/geometry_paper/main.tex`，文档类 `ctexart`，流程图用 TikZ，表用 `booktabs`。中文稿用 XeLaTeX 编译。
- 统计图：`handoff/geometry_paper/figures.py`，Matplotlib 与 Pillow。字体按本机已安装的 Microsoft YaHei、Noto Sans CJK SC、SimHei 选取。
- 网格检查：Open3D 0.19.0、Trimesh 4.11.3。没有可用的 Blender 插件，也不要为这篇论文去装。
- `mapbox-earcut==2.1.0` 只服务于已停止的整块缝合脚本。当前正文不需要它。
- scikit-image 的 marching cubes 只服务于已停止的轮廓外壳。

Consensus 与 Wolfram 曾有成功调用；Hugging Face 论文搜索在 2026-10-12 的记录里不可用。中期网页汇报用过 guizang-ppt，与这篇论文无关。
