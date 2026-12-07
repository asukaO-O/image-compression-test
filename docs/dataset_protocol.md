# 数据集协议

Kodak 24 张图约 15 MB，随仓库提交，克隆后即可使用。CLIC2020 test 完整 428 张约 1.6 GB，不放入 Git 普通历史；数据下载脚本和 SHA256 manifest 已提供。

## 1. Kodak

| 项目 | 约定 |
|---|---|
| 本地目录 | `data/kodak/` |
| 是否提交 Git | 是，24 张约 15 MB |
| 文件数 | 24 |
| 文件名 | `kodim01.png` … `kodim24.png`（保持官方名） |
| 来源 | `https://r0k.us/graphics/kodak/kodak/kodimNN.png` |
| 分辨率 | 官方原图，通常为 768×512 或 512×768；以 manifest 为准 |
| 颜色 | RGB，8-bit |
| 处理 | 不缩放、不裁剪、不重新编号 |

准备命令：

```powershell
python scripts/prepare_dataset.py --dataset kodak
```

脚本会逐张校验 PNG 可读性，并写入每张图的 SHA256、宽高和字节数。

## 2. CLIC2020 test

官方测试集由两个压缩包组成：

- Mobile test：`https://data.vision.ee.ethz.ch/cvl/clic/test/CLIC2020Mobile_test.zip`（约 722 MB）
- Professional test：`https://data.vision.ee.ethz.ch/cvl/clic/test/CLIC2020Professional_test.zip`（约 892 MB）
- 合并后共 **428** 张图（官方 test split）
  - 实际组成：Mobile 178 张 + Professional 250 张
  - 本地已校验：428 张，约 1.62 GB
  - 两个官方压缩包的字节数与 SHA256 记录在 `configs/dataset_manifest.json`

| 项目 | 约定 |
|---|---|
| 本地目录 | `data/clic2020/test/` |
| 是否提交 Git | 否，约 1.6 GB；使用下载脚本 |
| 下载缓存 | `data/clic2020/_downloads/`（不参与评测，不提交） |
| 文件数 | 428（完整 test split） |
| Split | 只使用官方 **test**；不得混入 validation 或 train |
| 处理 | 保留原始分辨率；评测时逐图读取 |

准备命令：

```powershell
# 由脚本下载约 1.6 GB 并解压
python scripts/prepare_dataset.py --dataset clic2020 --download-clic

# 或者使用已经下载好的本地 zip
python scripts/prepare_dataset.py --dataset clic2020 `
  --archive D:\downloads\CLIC2020Mobile_test.zip `
  --archive D:\downloads\CLIC2020Professional_test.zip
```

注意：

1. 不要为了凑目录结构而重命名或缩放原始图像；脚本会尽量保留原文件名。
2. 如果两个压缩包出现同名文件，脚本会加 archive 前缀并在输出中提示；以实际 manifest 为准。
3. CLIC 图像尺寸不一。学习型编码器会按 64 的倍数做 replicate padding；padding 后的像素计入码流字节，但 bpp 分母仍用原图 `W×H`。
4. FID 使用整个 test 集合时更有意义；Kodak 的 24 张图不适合单独支撑稳健 FID 结论。

## 3. 完整性检查

```powershell
python scripts/check_dataset.py
```

脚本会检查：

- 目录是否存在；
- 支持的图像文件数量；
- 是否有不可读文件；
- 是否有重复 stem（会影响按文件名配对）。

`configs/dataset_manifest.json` 记录：

- 数据来源 URL；
- Kodak 每张图的宽高、字节数、SHA256；
- CLIC2020 两个官方压缩包的字节数与 SHA256；
- 实际文件数与期望文件数。

## 4. 评测时的配对规则

- 原图与重建图按文件名 stem 配对，例如 `kodim01.png` ↔ `kodim01.png`。
- 重建图统一保存为 PNG。
- 原图与重建图尺寸必须完全一致；否则评测脚本报错。
- 不允许在评测阶段对某一方单独 resize、crop 或转颜色空间。
