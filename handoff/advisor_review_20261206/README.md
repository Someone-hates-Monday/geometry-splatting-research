# 导师汇报与三维对照材料

2026 年 12 月 6 日归档。汇报对象为秦老师。PPT 使用组员校订后的文字，包含训练与网格提取流程、八体素与四体素对照、补片原理与效果。

- [导师汇报 PowerPoint](advisor-report.pptx)，共 15 页，第 9、12 页包含旋转视频。
- [同版静态 PDF](advisor-report.pdf)，便于预览和投屏。旋转视频也可以单独播放。
- [scan105 八体素与四体素同步旋转](media/scan105-8h-vs-4h.mp4)，固定模型和深度观测，只改提取截断距离。
- [scan83 原 GGS 与窄带融合的四体素主网格同步旋转](media/scan83-ggs-vs-narrowband.mp4)，用于观察整套方案的输出。
- [scan83 鼻缘补片同机位三联对照](figures/scan83-nose-patch-same-view.png)，从左到右为原始 GGS、四体素主网格、补片后网格。视角 0000 下，归档补片图与重渲染的主网格按同一投影、光照和裁切对齐。
- [射线选取与三角面补片的三维示意](figures/ray-patch-principle-3d.png)，用于讲解机制。真实结果见同机位对照。
- [11 月 30 日公开研究报告 Word 存档](../geometry_paper/public_report_20261129/research-report-20261130.docx)，为当时版式的逐页图像。后续研究变更以[仓库论文 LaTeX](../geometry_paper/main.tex)为准。

## 分图目录

| 图文件 | 内容 |
| --- | --- |
| [fig00](figures/fig00_reference_and_mesh.pdf) | 参考照片与两套重建方案的三角网格 |
| [fig01](figures/fig01_training_and_extraction.pdf) | 训练与提取流程及两视角网格对照 |
| [fig02](figures/fig02_truncation_local_geometry.pdf) | 同机位局部放大、首交点深度差和剖面 |
| [fig03](figures/fig03_truncation_rule_and_metrics.pdf) | 截断规则及三场景固定模型对照 |
| [fig04](figures/fig04_training_ablation.pdf) | 训练约束消融的几何误差 |
| [fig05](figures/fig05_depth_screening.pdf) | 强筛选诊断掩码与三场景误差 |
| [fig06](figures/fig06_repair_evidence.pdf) | 图集原有的补片阶段评分与鼻缘画面。原有画面对比为原始 GGS 与最终补片，补片前后使用上面的三联图。 |
| [fig07](figures/fig07_generalization.pdf) | 历史十一组与新增四组补测分别报告 |

## 评分与来源

- scan105 的局部深度差计算两张网格沿同一像素射线的首交点位移，单位为体素边长 h。相机为 0008，h = 0.002 重建坐标单位。DTU 双向误差以毫米计。参见[固定模型八改四回执](../evidence_receipts/unified_geometry_gs/output_compare/metrics/scan105_no_dn_vs_ex_trunc4.json)。
- scan83 补片减少了机位 0000 的鼻缘露白。同模型的 DTU 整景误差从 0.957235 mm 增至 1.001048 mm。四体素主网格用于正式几何报告。补片后局部射线覆盖与侧视表现见[最终补片实验记录](../SCAN83_MESH_BLOCKS_AND_RESIDUAL_GAPS_20261130.md)。
- 原始网格和相机文件按[已有资产索引](../ASSETS_ON_GITHUB.md)恢复。[历史与补测回执](../defense_support_20261119/README.md)与[强筛选评分](../evidence_receipts/jia_20261117/unified_geometry_gs/output_compare/ggs_trust_rebuild_20261116/paired_results_20261117_154810.csv)可用于复核图表数据。
