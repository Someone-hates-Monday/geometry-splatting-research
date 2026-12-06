# scan83 鼻缘附近的共享边缝合试验

在归档的 scan83 四体素主网格上，鼻缘附近两处小型开边环已用原顶点闭合。新增 6 个面，10 条原单邻面边有了另一侧的面。这次选中的环距原展示补片两处中心约 11.61 和 3.94 像素（相机 0000，宽度折算为 950）。试验输入是发布资产中的 `ggs_pipeline/scan83/recon_post.ply`，未取得原展示补片的直接输入 `nose_rear_dense/recon_post.ply`。因此这份结果对应两个附近小环，原展示版的两处目标仍待拿到原件后验证。

| 项目 | 修补前 | 修补后 |
|---|---:|---:|
| 顶点 | 413261 | 413261 |
| 三角面 | 801112 | 801118 |
| 全网格单邻面边 | 31628 | 31618 |

重读写出的 PLY 后，顶点坐标与原三角面索引逐项相同。候选限于两个目标中心各 ±15 像素框内的简单、近共面凸闭环，沿原边界反向补面，拒绝跨度超过六体素、重复内部边及局部相交的候选。两处补片分别用 4 和 6 条边接入主体。全网格仍存在其他边界。

相机 0000 在宽度 950 和 1900 两档各多命中 1 个采样点，折算到 950 宽均为 (256, 239)。侧视 0008 和 0016 分别检查 950 宽，新增命中均为 0。四次检查均无采样丢失，原可见采样没有超过四分之一体素的深度变化。视觉收益仅限一个采样位置。没有做新的 DTU 误差评测。

## 复现

从仓库的 `unified_geometry_gs` 目录运行。环境使用 Python 3.12、Open3D 0.20.0、NumPy 和 SciPy。输入网格和相机文件的 SHA256、缝合用的原顶点编号、输出 SHA256 均见 [receipt.json](receipt.json)。网格使用未配准的 `recon_post.ply`，相机使用同目录的 `cameras.json`。

```bash
python research/pilot_scan83_shared_edge_stitch.py \
  --input output_compare/ggs_pipeline/scan83/recon_post.ply \
  --cameras output_compare/ggs_pipeline/scan83/cameras.json \
  --out output_compare/scan83_shared_edge_trial
```

输出是独立的 `stitch_trial.ply` 和 `receipt.json`。原输入、正式评测网格和展示补片无需覆盖。
