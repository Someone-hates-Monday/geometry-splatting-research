# 冻结模型、留出相机与网格复评

2026-11-29。相对路径以仓库根目录为起点。此次计算直接加载已有模型，不含高斯训练。研究报告入口为 `handoff/geometry_paper/main.tex`。

## 资产身份

`model_inventory.csv` 合并本地 unified_geometry_gs 下的三万步 PLY 与两个 GitHub Release 最终清单中的去重路径。项目本地共有 29 份 iteration_30000/point_cloud.ply，覆盖主配方、重建试点与其他实验分支。两个清单均未列出 ggs_baseline 的同名三万步高斯。历史两侧网格及其评价文件足以支持几何复评。扫描 69、106、114、118 的 ggs_baseline 在本次检索范围内没有记录。不同目录的同场景资产不能互换方法身份。

## 朱正泽部分：同模型提取资源测量

输入为 ggs_trust_rebuild_20261116 下 scan24、105、122 的三万步高斯。每份 identity 文件记录模型、相机、配置的 SHA256。历史重建训练日志的进度条总时长分别是 46:31、25:39、26:28，三份均为 no_dn，缺同条件基线训练日志，无法据此计算训练加速比。

在 Ubuntu WSL 的 uggs 环境中，从 unified_geometry_gs 调用 `OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python ../handoff/paper_evidence/20261129/bench.py`。新复测须使用独立输出目录，避免混入现有 CSV。三场景均按截断乘数 8、4 各预热一次，再以 8、4、4、8、8、4 顺序交错测量。每轮使用独立进程和新输出位置，文件系统使用自然热缓存，不主动清缓存。每个边界先同步 CUDA。代码只在内存中为生产提取函数插入计时标记；保留原始计算及写盘逻辑。运行时导入及模型加载并入 load_s，render_s 含深度和颜色的 GPU 到 CPU 拷贝，fuse_s 含融合准备及 CPU TSDF 积分，mesh_io_s 含提取、后处理与两次 PLY 写盘。wall_s 为父进程测量的完整子进程耗时（含启动退出）。torch_peak 为 PyTorch 分配器峰值字节，不含 Open3D CPU 内存、驱动或全卡采样。

环境为 RTX 5090 Laptop GPU 24 GiB、驱动 616.92、Intel Core Ultra 9 275HX、PyTorch 2.12.0.dev20260314+cu128、Open3D 0.19.0。源文件 mesh_extract.py 的 SHA256 为 4c1b996021ae9a661a0155d7b5c325f1fc339ec8eeaa4796771bb88c47dba033。runtime_raw.csv 含 24 行，runtime_medians.csv 按场景和截断乘数给出三轮正式测量的中位数。相同截断设置的网格面数和大小见原表；PLY 采用后处理版本。该表不作为重建版与旧版网格逐位相同的证明。

## 黄宜恒部分：核对留出身份并重放已有模型

camera_coverage.csv 比较两侧 cfg_args、cameras.json 与原始图像名。主表 scan83、63、55 两侧都是 eval=False，且相机覆盖全部图像。独立的 factor_holdout55_v2 保存 eval=True 的两份完整三万步模型，camera split 及两个分支的归档记录均可核对。cameras_split.json 给出该试验 42/7 的划分，metrics_per_view.csv 保存归档训练及测试视角两种指标的差值。

在相同环境下运行 replay_views.py，可得到七个测试视角的 L1、全 RGB PSNR 和 SSIM。核验原 PLY 哈希；十四个重放 PSNR 与归档相同。原始选定相机为排序最前的测试相机 0000。两个热图均采用平均通道绝对误差及 [0,0.15] 固定色标。项目报告中的图由 holdout_figure.py 生成。legacy64/factor64 是计算导数的实验分支，只用于这项试验，主表基线和最终配方的新视角收益仍待独立对照。

## 孙浩成部分：评测采样稳定性

reevaluate.py 直接读取原 ggs_baseline 与 ggs_pipeline 下的 recon_aligned.ply，独立使用官方 GT 与项目 DTU evaluator 的网格模式，参数沿用默认值。scan55、63、83 各两支，种子 0、1、2；每个 JSON 保存输入哈希、种子、命令和三项指标。重跑在临时目录计算彩色误差点云。评测器 SHA256 为 571d8401c0d31984c82b57cf51230102bfaccb29047f8d610f34e6437ff6cc44。相机与模型固定，改变的是点云采样随机性。多组独立训练的稳定性不能由这组三种评测种子估计。
