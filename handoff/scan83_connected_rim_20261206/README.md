# scan83 鼻缘两处目标的连续接缝补面

在归档的 scan83 四体素主网格上，沿真实后层开边分别向鼻部上缘、左缘的目标扩展。补片取原展示实验中的相机 0000 和两个定位坐标。输入是四体素主网格，原展示实验中间产物 `nose_rear_dense/recon_post.ply` 未包含在本次汇报资产。

| 目标 | 共享的原边界边 | 新面 | 宽度 2850 的目标区域新增命中 |
| --- | ---: | ---: | ---: |
| 鼻部上缘 | 11 | 20 | 114 |
| 鼻部左缘 | 25 | 48 | 200 |

回读 PLY 后确认每条接缝边各有一张原三角面和一张新增三角面，两处各自的新增面均为单一边连通分量。原 413261 个顶点的坐标和 801112 个面的索引完全一致。每处中心在宽度 2850、3325、3800 均由透空变成命中对应的新面。候选通过局部三角面相交检查。正面三档全幅新增命中为 39、246、487，侧视 0008、0016 为 6、0；五组均无命中丢失，已有首交点无超过四分之一体素的位置变化。

这两处形成位置连续的局部表面。补片另一侧仍有开放边，全网格开放边数为 31628 → 31628，尚未封闭整条开口。两处邻近同一条 500 边的大环，左侧前后边缘在深度方向明显分层，因此没有用跨层三角片封整圈。对照图保留了周围仍然缺失的区域。未重跑 DTU 整景评价。

- [实际网格射线对照图](target_coverage.png)，绿色是新表面，小圆圈是原目标中心。
- [数值回执](receipt.json)、[回读验证](mesh_verification.json)、[网格增量](mesh_delta.json)。增量包含新顶点坐标、颜色索引和新面的全局索引，可对同 SHA256 输入重建几何。

## 复现

在 `unified_geometry_gs` 目录使用 Python 3.12、Open3D 0.20.0、NumPy、SciPy 和 Pillow。使用未配准的 `recon_post.ply` 和同版本 `cameras.json`。运行后在新输出目录取得完整 `connected_rim.ply`。

```bash
BASE=output_compare/ggs_pipeline/scan83
OUT=output_compare/scan83_connected_rim_20261206
python research/pilot_scan83_connected_rim.py --input "$BASE/recon_post.ply" --cameras "$BASE/cameras.json" --out "$OUT"
python research/verify_connected_rim.py --input "$BASE/recon_post.ply" --cameras "$BASE/cameras.json" --result "$OUT"
```
