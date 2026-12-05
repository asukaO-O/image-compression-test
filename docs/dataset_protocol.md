# Dataset Protocol（待组内确认）

## Kodak
- 本地目录：`data/kodak/`
- 保留官方文件名和原始分辨率。
- 不在评测脚本中静默缩放或裁剪。

## CLIC2020
- 本地目录默认：`data/clic2020/test/`
- 请核实使用的是哪个官方 split（test / validation），并在实验记录中写清楚。
- 不要把 validation 和 test 的结果混在同一张曲线中。

## 数据完整性
- 记录下载来源、版本、split 和文件数量。
- 评测前检查文件是否可读取、是否存在重复文件名。
