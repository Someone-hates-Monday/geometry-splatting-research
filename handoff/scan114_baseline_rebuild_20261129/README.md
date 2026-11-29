# scan114 原 G-GS 基线补测（同学 A）

本次原基线使用 64 张照片、30000 步、`lambda_depth_normal=0.05`、体素 0.002、截断乘数 8。已有 P5 网格只做 seed=0 复评，没有重训或覆盖。两侧均使用同一官方 DTU 数据集和 `dtu_eval/eval.py`。

| 指标（mm） | 原 G-GS 基线 | P5 最终配方 | P5 减基线 |
| --- | ---: | ---: | ---: |
| overall | 0.3028710287118441 | 0.3090160498877558 | 0.006145021175911647 |
| d2s | 0.24731248607257778 | 0.25046762644079934 | 0.003155140368221565 |
| s2d | 0.35842957135111053 | 0.36756447333471226 | 0.009134901983601729 |

**结论：scan114 在这次同 seed 评测中退化，overall 增加约 0.006145 mm。** 这四组补测应单列扩展表，不并入原十一组平均。

## 可核对文件

- 原始结果：[`base_eval0/vis/results.json`](base_eval0/vis/results.json)、[`p5_eval0/results.json`](p5_eval0/results.json)。两份 `eval_seed` 均为 0，`overall=(d2s+s2d)/2`。
- 基线评测回执：[`base_eval0/eval_receipt.json`](base_eval0/eval_receipt.json)，退出码 0。
- 训练身份：[`model/cfg_args`](model/cfg_args)、[`model/cameras.json`](model/cameras.json)、[`source_commit.txt`](source_commit.txt)、[`environment.txt`](environment.txt)。训练时源码提交为 `9c7f4ee21a3ea9f758fe4b131da7490fbf1384f1`；后来拉取至 `7bee7a5`，本次使用的 `unified_geometry_gs` 源码未变。
- 完整命令：[`train.command`](train.command)、[`extract.command`](extract.command)、[`base_eval.command`](base_eval.command)、[`p5_eval.command`](p5_eval.command)。执行脚本：[`run_scan114_baseline.sh`](run_scan114_baseline.sh)、[`resume_scan114_eval.sh`](resume_scan114_eval.sh)。
- 日志：[`train.log.gz`](train.log.gz)、[`extract.log`](extract.log)、[`base_eval.log`](base_eval.log)、[`p5_eval.log`](p5_eval.log)。首次评测因缺少 scikit-learn 中断，已补装后重跑成功；原报错保存在 [`base_eval0_failed_missing_sklearn/parent.log`](base_eval0_failed_missing_sklearn/parent.log)。
- 大文件位置、字节数和 SHA256：[`manifest.json`](manifest.json)。文件在本机 D 盘 WSL 资产区，未上传到 Git。

输入照片：`/opt/geometry-compare-assets/dtu/DTU/scan114/images`。官方评价目录：`/opt/geometry-compare-assets/unified_geometry_gs/dtu_eval/Offical_DTU_Dataset`。本机运行目录：`/opt/geometry-compare-assets/unified_geometry_gs/output_compare/baseline_rebuild_20261129_172156/scan114`。环境为 RTX 4060 Laptop GPU、Python 3.12.3、PyTorch 2.5.1+cu121、Open3D 0.20.0，评测补装 scikit-learn 1.7.2。
