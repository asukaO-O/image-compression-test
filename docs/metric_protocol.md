# 图像压缩评测协议（Week 1 冻结版）

- 协议版本：`2026-12-05.1`
- 适用范围：Kodak、CLIC2020 test；BPG 与 CompressAI 学习型基线
- 对应代码：`evaluation/`、`configs/metrics.yaml`
- 原则：**先固定协议，再比较数字**。任何人不得在单次实验中临时改变预处理或指标实现。

## 1. 图像输入

| 项目 | 固定约定 |
|---|---|
| 颜色空间 | RGB |
| 通道顺序 | R, G, B |
| 数据类型 | `uint8` |
| 取值范围 | `[0, 255]` |
| 尺寸处理 | 不缩放、不裁剪、不旋转；重建图必须与原图同尺寸 |
| 读取方式 | Pillow `Image.open(...).convert("RGB")`，再转 NumPy |
| PNG 保存 | `compress_level=6` |

评测脚本如果发现原图与重建图尺寸不同，会直接报错，不会静默 resize 或 crop。

## 2. 逐图指标

### 2.1 PSNR

对单张图像的全部像素、全部通道计算：

\[
\mathrm{MSE} = \frac{1}{HWC}\sum_{i,j,c}(x_{i,j,c}-\hat{x}_{i,j,c})^2
\]

\[
\mathrm{PSNR} = 10\log_{10}\frac{255^2}{\mathrm{MSE}}
\]

- `data_range = 255`
- 同一图像 `MSE = 0` 时记为 `inf`
- 数据集汇总：24 张图 PSNR 的算术平均

### 2.2 LPIPS

- 实现：`lpips==0.1.4`
- backbone：AlexNet（官方 ImageNet 预训练权重 + 官方线性层权重）
- 输入归一化：`[0, 255] -> [-1, 1]`
- 单图计算，数据集汇总为算术平均
- 模型在首次调用时加载并缓存

### 2.3 DISTS

- 实现：`DISTS-pytorch==0.1`
- backbone：VGG16（官方实现）
- 输入归一化：`[0, 255] -> [0, 1]`
- 单图计算，数据集汇总为算术平均

## 3. 集合指标 FID

- 实现：`pytorch-fid==0.3.0`
- 特征提取器：TensorFlow 版 InceptionV3 权重
- 特征维度：pool3，2048
- 预处理：bilinear resize 到 299×299；像素 `[0,1]` 再归一化到 `[-1,1]`
- 统计粒度：**整个图像集合**，不是单图指标
- batch size：8；如果集合内图像尺寸不一致（Kodak 同时有 768×512 和 512×768），逐张提取，等价于 batch size 1，避免不同尺寸无法堆叠
- DataLoader workers：0（Windows 稳定优先）
- 记录样本数 `fid_sample_count`

重要限制：Kodak 只有 24 张图，FID 的协方差估计非常不稳定，只能作为 sanity check，不能据此下“感知质量更好”的强结论。需要稳健 FID 时应使用更大的 CLIC2020 test 集合。

## 4. bpp

\[
\mathrm{bpp} = \frac{8 \times \text{bitstream file bytes}}{W \times H}
\]

- 分子必须是**磁盘上真实码流文件的完整字节数**。
- 分母是原图宽高 `W × H`，不是 padding 后的尺寸。
- 以下内容全部计入码流：
  - 熵编码后的所有 latent 流；
  - 解码所需的 shape、模型标识、质量参数；
  - CompressAI 的 GIC1 容器头和 JSON 元数据；
  - 任何超先验/辅助流；
  - padding 后实际编码的像素。
- **禁止**用熵模型估计的 bpp 替代真实文件大小。
- **禁止**只统计 payload 而漏掉容器头。

### 4.1 BPG 码流边界

- `bpgenc` 生成的单个 `.bpg` 文件即完整码流。
- 固定 `-q`（22/27/32/37）、`-f 444`、`-b 8` 解码。
- 不额外传输调色板、side info 或其他文件。

### 4.2 CompressAI 码流边界

学习型基线使用自定义 GIC1 容器：

```text
magic(4) + version(1) + codec_id(1) + model_id(1) + quality(1)
+ original H/W(8) + padded H/W(8) + metadata_length(4)
+ JSON metadata (chunk lengths + latent shape)
+ concatenated entropy-coded chunks
```

- 容器头与 JSON 元数据计入 bpp。
- 模型权重不传输；`model_id + quality` 用于选择组内共享的同一权重。
- 解码时必须使用与 `model_id/quality` 对应的模型。

## 5. 聚合与报告

- 逐图指标：先对每张图计算，再对图像集合取算术平均。
- FID：只在集合级计算一次，**不得**把 FID 平均到每张图。
- `results/metrics.csv` 每行对应一个实验（一个 codec + 一个质量点）。
- `results/<run>/per_image.csv` 保存逐图数字，便于交叉验收。
- 任何异常（尺寸不一致、缺码流、缺重建图）必须报错或显式 warning，不能静默跳过。

## 6. 固定软件版本

| 组件 | 版本 |
|---|---|
| Python | 3.12.10 |
| NumPy | 1.26.4 |
| PyTorch | 2.15.0（CPU wheel） |
| torchvision | 0.29.2 |
| CompressAI | 1.2.8 |
| lpips | 0.1.4 |
| DISTS-pytorch | 0.1 |
| pytorch-fid | 0.3.0 |
| BPG | 0.9.8 |

设备和 CUDA 状态会写入每个 `experiment.json` / `summary.json`。跨成员比较时，至少保证 Python、PyTorch、指标库版本一致。

## 7. 一致性验收

同一组输入、同一配置文件、同一软件版本下：

- PSNR、bpp：应逐位一致（PSNR 对 uint8 是确定性的）。
- LPIPS、DISTS：CPU 上应基本一致；不同设备/不同 PyTorch 版本可能有微小浮点差异。
- FID：应一致；若设备不同，允许很小差异。

使用以下命令比较两位成员的逐图结果：

```powershell
python scripts/compare_metrics.py --a results/<run>/per_image.csv --b <另一成员>/per_image.csv
```

默认容差：`rtol=1e-4`、`atol=1e-6`。若超过容差，先核对：
1. 是否使用了同一 Git commit；
2. 是否使用了同一模型权重和质量参数；
3. 是否有人改了 resize/crop/颜色空间；
4. 是否把容器头或某条 latent 流漏出 bpp。
