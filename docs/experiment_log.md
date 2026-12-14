# Experiment Log

每次实验至少记录：实验 ID、日期、负责人、Git commit、数据集/split、编码器与版本、模型权重来源与 SHA256、质量参数、码流统计边界、评测协议版本、运行环境、结果位置和备注。

## 2026-12-05 — Week 1 Kodak 参考实验

### 运行环境

| 项目 | 值 |
|---|---|
| 操作系统 | Windows 11 |
| Python | 3.12.10 |
| PyTorch | 2.15.0（CPU wheel，`torch.cuda.is_available() == False`） |
| torchvision | 0.29.2 |
| CompressAI | 1.2.8 |
| NumPy | 1.26.4 |
| pandas | 2.2.3 |
| lpips | 0.1.4 |
| DISTS-pytorch | 0.1 |
| pytorch-fid | 0.3.0 |
| BPG | 0.9.8 |
| 评测协议 | `2026-12-05.1` |

### 1. BPG 参考编码

| 项目 | 值 |
|---|---|
| 实验 ID | `bpg_kodak_q22`、`bpg_kodak_q27`、`bpg_kodak_q32`、`bpg_kodak_q37` |
| 日期 | 2026-12-05 |
| 负责人 | zood1.5. |
| 数据集 | Kodak，24 张，原始分辨率 |
| 编码器 | BPG 0.9.8，`bpgenc` / `bpgdec` |
| 质量参数 | `-q 22, 27, 32, 37` |
| 色度格式 | `-f 444`（不做色度下采样） |
| 解码位深 | 8-bit PNG |
| 码流边界 | 单个 `.bpg` 文件；文件全部字节计入 bpp |
| 结果位置 | `experiments/bpg_kodak/quality_<q>/`、`results/metrics.csv` |

### 2. CompressAI Scale Hyperprior 学习型基线

| 项目 | 值 |
|---|---|
| 实验 ID | `compressai_bmshj2018_hyperprior_kodak_q1` … `q4` |
| 日期 | 2026-12-05 |
| 负责人 | zood1.5. |
| 数据集 | Kodak，24 张，原始分辨率 |
| 模型 | `bmshj2018-hyperprior`（Ballé et al., Scale Hyperprior 的 CompressAI 实现） |
| 质量参数 | CompressAI quality 1, 2, 3, 4 |
| 预训练权重 | CompressAI model zoo，`https://compressai.s3.amazonaws.com/models/v1/` |
| 码流边界 | GIC1 容器：文件头 + JSON 元数据 + 全部熵编码 latent 流 |
| padding | 64 的倍数，replicate；Kodak 768×512/512×768 均无需 padding |
| 结果位置 | `experiments/compressai_bmshj2018_hyperprior_kodak/quality_<q>/`、`results/metrics.csv` |

预训练权重 SHA256：

| quality | checkpoint | SHA256 |
|---|---|---|
| 1 | `bmshj2018-hyperprior-1-7eb97409.pth.tar` | `7eb97409f2dcdd46afdd3cab13d288b76aa787dc74cfc4794988aa7504bb71fe` |
| 2 | `bmshj2018-hyperprior-2-93677231.pth.tar` | `9367723108465d5dc3b5471fd3436a39eef8eca15e9329589afa9b6d272bb98f` |
| 3 | `bmshj2018-hyperprior-3-6d87be32.pth.tar` | `6d87be32fcd1b2649edf01b6112acfcbb40a9b17088ed5030d0a310de58c430c` |
| 4 | `bmshj2018-hyperprior-4-de1b779c.pth.tar` | `de1b779c71f3e8ebe761ab61a5cf2365d5f85d65da9bfb2bbc1e129eb233a1a2` |

## 结果汇总

> 数字以 `results/metrics.csv` 为准；下表在评测完成后回填。

| 实验 ID | Codec | Quality | bpp | PSNR (dB) | LPIPS | DISTS | FID |
|---|---|---:|---:|---:|---:|---:|---:|
| `bpg_kodak_q22` | BPG 4:4:4 | 22 | 1.9297 | 41.4789 | 0.0310 | 0.0310 | 3.2917 |
| `bpg_kodak_q27` | BPG 4:4:4 | 27 | 1.1997 | 38.2599 | 0.0561 | 0.0534 | 8.2076 |
| `bpg_kodak_q32` | BPG 4:4:4 | 32 | 0.6847 | 34.8575 | 0.1046 | 0.0878 | 18.8579 |
| `bpg_kodak_q37` | BPG 4:4:4 | 37 | 0.3516 | 31.5947 | 0.1906 | 0.1331 | 39.8709 |
| `compressai_..._q1` | bmshj2018-hyperprior | 1 | 0.1327 | 27.5780 | 0.3761 | 0.2285 | 100.7946 |
| `compressai_..._q2` | bmshj2018-hyperprior | 2 | 0.2103 | 29.1916 | 0.2989 | 0.1918 | 72.9122 |
| `compressai_..._q3` | bmshj2018-hyperprior | 3 | 0.3213 | 30.9644 | 0.2284 | 0.1587 | 51.0589 |
| `compressai_..._q4` | bmshj2018-hyperprior | 4 | 0.4798 | 32.8267 | 0.1641 | 0.1283 | 36.5716 |

完整的逐图数字在 `results/<run>/per_image.csv`；汇总在 `results/metrics.csv` 与 `results/metrics.json`；曲线在 `results/rd_curves/`。

## 实验解释注意事项

1. 这是 Week 1 的**管线验证**，不是对“学习型压缩 vs 传统编码”的研究结论。BPG 是成熟的传统编码器，且这里使用 4:4:4、较高质量点；`bmshj2018-hyperprior` 是较早的 Scale Hyperprior 实现，quality 1–4 偏向低码率。两者在 Kodak 上的相对位置不能直接推广到 HiFiC、MS-ILLM 或扩散式方法。
2. BPG 在本组实验结果中 PSNR 更高，并不表示学习型压缩没有价值；后续应在相同 bpp 点、相同数据集和相同感知指标下比较更强的学习型基线。
3. Kodak 只有 24 张图，FID 只能作为 sanity check；需要稳健的集合级结论时应使用 CLIC2020 test 的 428 张图。
4. 学习型码流的 bpp 包含 GIC1 容器头与 JSON 元数据；在 768×512 图像上这部分开销约 0.002–0.004 bpp，不能忽略，也不能只统计 payload。
5. 本次实验在 CPU 上完成；若改用 CUDA，需要重新记录设备，并用 `scripts/compare_metrics.py` 检查指标差异。

## 备注

1. Kodak 只有 24 张图，FID 的协方差估计不稳定，只能作为 sanity check。
2. Kodak 同时包含 768×512 与 512×768；FID 在混合尺寸时逐张提取 Inception 特征，避免 batch 堆叠失败。
3. 学习型基线的 bpp 使用 GIC1 容器文件的真实大小，包含容器头与 JSON 元数据。
4. 本次实验在 CPU 上运行；若改用 CUDA，需在实验记录中写明设备，并用 `scripts/compare_metrics.py` 检查与 CPU 参考的差异。
5. 本次运行时代码尚未提交；提交后应在下方补充最终 Git commit，确保实验与代码版本可追溯。

## Git commit

- 实验代码与结果提交：`a8e66e2` — `Add Week 1 compression evaluation pipeline and Kodak baselines`
- 实验运行期间仓库 HEAD 为 `be98c02`，工作区包含上述未提交代码；`a8e66e2` 固化了实际运行所用的同一套代码与结果。
- 运行环境与 Git 状态也保存在各 `experiment.json` / `summary.json` 中。

## 2026-12-10 — Kodak MS-ILLM 参考实验

- 实验 ID 为 msillm_kodak_q3 至 msillm_kodak_q6。数据集使用 Kodak 全部 24 张图，保持原始尺寸。
- 运行基于仓库 3f845b7 及本次 MS-ILLM 适配。编码环境使用 Windows、Python 3.10.11、PyTorch 2.0.1 CPU、torchvision 0.15.2、CompressAI 1.2.8 和 NeuralCompression 0.3.0。评测使用主 Python 3.12 环境及协议 2026-12-05.1。
- 使用作者发布的 q3–q6 预训练权重。权重采用 CC BY-NC 4.0，保存于项目内 .cache/torch/hub/checkpoints/。[权重发布说明](https://github.com/facebookresearch/NeuralCompression/pull/211) · [权重许可](https://github.com/facebookresearch/NeuralCompression/blob/main/WEIGHTS_LICENSE)
- 码率按磁盘中的完整 MSI1 文件计算，包含主 latent 与超先验 latent 的熵编码数据、25 字节文件头和解码元数据。模型权重由编解码两端预先共享。
- 码流及重建图位于 experiments/msillm_kodak/quality_<q>/，逐图结果位于 results/msillm_kodak_q<q>/per_image.csv。统一汇总位于 results/metrics.csv 与 results/metrics.json。

| 质量点 | 目标 bpp | 实测 bpp | PSNR (dB) | LPIPS | DISTS | FID |
|---|---:|---:|---:|---:|---:|---:|
| q3 | 0.14 | 0.1540 | 27.5320 | 0.07322 | 0.08094 | 22.3463 |
| q4 | 0.3 | 0.2966 | 29.6340 | 0.04506 | 0.06161 | 13.9775 |
| q5 | 0.45 | 0.4332 | 31.0333 | 0.03200 | 0.04859 | 11.6083 |
| q6 | 0.9 | 0.7100 | 33.2120 | 0.01801 | 0.03345 | 6.6503 |

Kodak 的 FID 使用 24 张图，只作流程检查。q6 标称 0.9 bpp，曲线按 0.7100 bpp 的实际文件码率定位。

逐图核对了 q3–q6 的 96 份 MSI1 文件大小与 bpp。q6 的 24 份磁盘码流独立解码后，与保存的 PNG 像素逐一比较，最大像素差为 0。

### 检查点校验

| 质量点 | 文件名 | 字节数 | SHA256 |
|---|---|---:|---|
| q3 | msillm_target_0.14bpp.ckpt | 725978689 | e7d05b636b120db5b420d378545ebb0b77669e86a8348eeb9c94fbe30db8394d |
| q4 | msillm_target_0.3bpp.ckpt | 725978524 | 4cebee063ed04ce3d432e70a5e1063593f5faf6c4d00ed1ff42b5dbd39941baf |
| q5 | msillm_target_0.45bpp.ckpt | 725978689 | 5db97774ab3738be3f4f4011e9152fe60a364911e416f509ecf32c2510102866 |
| q6 | msillm_target_0.9bpp.ckpt | 725978524 | 90796ad3c3cec3d276269227d27f848d99dfb619b1729fc1f84e99a91eba9104 |
