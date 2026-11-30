# 给下一个 agent（2026-11-30）

先读这一份，再改论文或补洞实验。人类已要求结束新的大缺口补面，并用已有结果包装论文。

## 论文现在采用什么

正文在 `handoff/geometry_paper/main.tex`。默认输出仍是四体素主网格。展示补洞只保留 scan83 对照图中间一列的**原定向补片**：同一份三万步窄带模型、同一批 64 张中值深度，先取局部八体素表面，再追加十二体素候选面。不重新训练。原始 GGS 只作对照。

数字只从 `handoff/SCAN83_MESH_BLOCKS_AND_RESIDUAL_GAPS_20261130.md` 的「原定向补片（八体素后加十二体素）」一行及其改前读数取用，种子 0：

| | 脸部透空，950 / 1900 像素宽 | d2s / s2d / overall（mm） |
|---|---:|---:|
| 四体素主网格 | 207 / 779 | overall 0.957235 |
| 原定向补片 | 17 / 29 | 0.715540 / 1.286887 / 1.001214 |

d2s 与 s2d 是微孔试验改写前、仍为原定向补片时的读数。四体素主网格在该文件里只给出 overall，不要从别的交接补 d2s 或 s2d。透空数是相机 0000 脸部框内的射线采样，不是三维孔洞个数。

图是 `handoff/geometry_paper/images/scan83_directed_patch.png`，从 `unified_geometry_gs/output_compare/scan83_mesh_blocks_20261130/comparison_residual/face_comparison.png` 裁掉右侧「追加微孔补片」，只留「GGS 基线」和「原定向补片」。

## 不要继续、也不要写进正文

下列试验已停止。记录可以留在交接里，不要再跑下一档，也不要把它们写成论文方法：

- 整块缝合、微孔追加、鼻缘后层、鼻部两处手工定点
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
