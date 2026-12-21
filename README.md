# 图像压缩基准测试环境

我用这个仓库维护 BPG、Scale Hyperprior 和 MS-ILLM 的基线结果。复现论文或验证自己的想法时，固定数据集、码率统计方式和评价指标，方便回头比较。

目前在验证外部视觉先验能否改善低码率重建。第一阶段用冻结的 MS-ILLM q3 生成预览图，重点看**算上辅助码流后，同等总码率下能否比原基线恢复更多细节**。

## 日常使用

| 要做的事 | 入口 |
|---|---|
| 查 Kodak 基线 | [汇总表](results/metrics.csv) · [RD 曲线](results/rd_curves/rd_curves.png) |
| 回看外部纹理预实验 | [实操笔记](external_prior/README.md) · 本地报告 `experiments/external_prior_v1/full/report.md` |
| 复现 CoD | [CoD 基线](baselines/cod/README.md)，与个人预实验分开运行 |
| 接入新的论文模型 | [公共评测与基线对照](docs/week6_reproduction.md) · [模型接入](docs/model_integration.md) |
| 查实验条件 | [评测协议](docs/metric_protocol.md) · [实验日志](docs/experiment_log.md) |

在本机 PowerShell 中进入项目，先用两张 Kodak 图片检查 BPG 和评测流程。

```powershell
Set-Location 'D:\桌面\码\generative_image_compression\project1'
.\.venv\Scripts\Activate.ps1
python scripts/check_environment.py
python scripts/reproduce_week1.py --limit 2 --skip-learned
```

快速测试写入 `results_smoke/`。正式对比只看 `results/`。外部先验首轮结果保留在本地，重跑时按实操笔记设置新的 `PRIOR_RUN_NAME`，避免覆盖原始记录。

## 已跑通的基线结果（Kodak，24 张）

| 实验 | bpp | PSNR | LPIPS | DISTS | FID |
|---|---:|---:|---:|---:|---:|
| BPG q22 | 1.9297 | 41.48 | 0.0310 | 0.0310 | 3.29 |
| BPG q27 | 1.1997 | 38.26 | 0.0561 | 0.0534 | 8.21 |
| BPG q32 | 0.6847 | 34.86 | 0.1046 | 0.0878 | 18.86 |
| BPG q37 | 0.3516 | 31.59 | 0.1906 | 0.1331 | 39.87 |
| CompressAI q1 | 0.1327 | 27.58 | 0.3761 | 0.2285 | 100.79 |
| CompressAI q2 | 0.2103 | 29.19 | 0.2989 | 0.1918 | 72.91 |
| CompressAI q3 | 0.3213 | 30.96 | 0.2284 | 0.1587 | 51.06 |
| CompressAI q4 | 0.4798 | 32.83 | 0.1641 | 0.1283 | 36.57 |

说明：

- BPG 是成熟传统编码器，且使用 4:4:4；`bmshj2018-hyperprior` 是较早的学习型实现，quality 1–4 偏低码率。**这不是“学习型压缩不如传统编码”的研究结论**。
- Kodak 只有 24 张图，FID 方差很大，只适合 sanity check；稳健结论用 CLIC2020 test 428 张。
- 完整数字见 [results/metrics.csv](results/metrics.csv)，逐图数字在 `results/<run>/per_image.csv`。

### MS-ILLM（q3–q6）

| 质量点 | 目标 bpp | 实测 bpp | PSNR (dB) | LPIPS | DISTS | FID |
|---|---:|---:|---:|---:|---:|---:|
| q3 | 0.14 | 0.1540 | 27.5320 | 0.07322 | 0.08094 | 22.3463 |
| q4 | 0.3 | 0.2966 | 29.6340 | 0.04506 | 0.06161 | 13.9775 |
| q5 | 0.45 | 0.4332 | 31.0333 | 0.03200 | 0.04859 | 11.6083 |
| q6 | 0.9 | 0.7100 | 33.2120 | 0.01801 | 0.03345 | 6.6503 |

q6 的 0.9 bpp 是检查点的目标码率，Kodak 上以实测的 0.7100 bpp 绘制。

---

## 评测协议摘要

完整协议见 [docs/metric_protocol.md](docs/metric_protocol.md)。

- 颜色：RGB，8-bit uint8，`[0,255]`；
- 不 resize、不 crop；原图与重建图必须同尺寸；
- PSNR：`data_range=255`，逐图计算后算术平均；
- LPIPS：`lpips==0.1.4`，AlexNet，输入 `[-1,1]`；
- DISTS：`DISTS-pytorch==0.1`，VGG16，输入 `[0,1]`；
- FID：`pytorch-fid==0.3.0`，InceptionV3 pool3 2048 维，集合级指标；
- bpp：`8 × 真实码流文件字节数 / (原图 W × H)`。

bpp 特别约定：

- 所有解码必需内容都计入：容器头、JSON 元数据、超先验/辅助流、padding 后实际编码的像素；
- 不允许用熵模型估计值替代真实文件大小；
- 不允许只统计 payload 而漏掉容器头。

---

## 压缩与评测命令

```powershell
# BPG
python scripts/run_compression.py --config configs/experiments/bpg.yaml

# CompressAI Scale Hyperprior
python scripts/run_compression.py --config configs/experiments/compressai_hyperprior.yaml

# 标准 experiment 目录
python scripts/evaluate.py --experiment experiments/bpg_kodak/quality_22 --dataset data/kodak

# 评测外部模型输出
python scripts/evaluate_external.py --name mycodec_kodak_q1 --dataset kodak `
  --reconstructions D:\paper\recon --bitstreams D:\paper\bitstreams --codec mycodec --quality 1

# RD 曲线 / 一致性比较
python scripts/plot_rd_curve.py --results results/metrics.csv
python scripts/compare_metrics.py --a results/bpg_kodak_q22/per_image.csv --b other.csv
```

### 一键复现与测试

```powershell
python scripts/reproduce_week1.py
python scripts/reproduce_week1.py --limit 2 --skip-learned
python -m unittest discover -s tests -v
```

`--limit` 的结果写入 `results_smoke/`，不会覆盖正式 `results/`。

---

## 输出结构

```text
experiments/
└── bpg_kodak/
    └── quality_22/
        ├── bitstreams/kodim01.bin
        ├── reconstructions/kodim01.png
        ├── metadata/kodim01.json
        └── experiment.json

results/
├── metrics.csv
├── metrics.json
├── bpg_kodak_q22/
│   ├── per_image.csv
│   └── summary.json
└── rd_curves/
    ├── rd_curves.png
    ├── rd_psnr.png
    ├── rd_lpips.png
    ├── rd_dists.png
    └── rd_fid.png
```

`experiments/` 下的码流和重建图不提交 Git；`results/` 只提交汇总 CSV/JSON 和小曲线图。

---

## 重跑 Kodak 基线

### 跑完整 Kodak 基线

```powershell
python scripts/reproduce_week1.py
```

这会跑 BPG 和 CompressAI `bmshj2018-hyperprior` 各 4 个质量点 × 24 张图，并计算全部指标。CPU 上完整评测通常需要十几分钟。`bmshj2018-hyperprior` 对应 Ballé 等人的 Scale Hyperprior（ICLR 2018）。

结果：

- [results/metrics.csv](results/metrics.csv)：每个实验一行；
- [results/metrics.json](results/metrics.json)：完整 summary；
- [results/rd_curves/rd_curves.png](results/rd_curves/rd_curves.png)：RD / rate-perception 曲线。

### 复现 Kodak MS-ILLM 基线

MS-ILLM（Muckley 等，ICML 2023）使用 NeuralCompression 发布的 q3–q6 权重。用独立的 Python 3.10 环境运行编解码，用主 `.venv` 运行统一评测。模型权重采用 CC BY-NC 4.0。[原论文](https://proceedings.mlr.press/v202/muckley23a.html) · [权重许可](https://github.com/facebookresearch/NeuralCompression/blob/main/WEIGHTS_LICENSE)

```powershell
py -3.10 -m venv .venv-msillm
$msillmPython = ".\.venv-msillm\Scripts\python.exe"
& $msillmPython -m pip install --upgrade pip
& $msillmPython -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cpu
& $msillmPython -m pip install numpy==1.26.4
.\scripts\build_compressai_windows.bat .venv-msillm
& $msillmPython -m pip install neuralcompression==0.3.0
& $msillmPython -m pip check
```

Windows 构建 CompressAI 需要安装 Visual Studio 2022 的 C++ 桌面开发组件。首次运行会获取缺少的权重，每个约 726 MB。已有权重时，可按 [实验日志](docs/experiment_log.md) 的文件名和 SHA256 核对后，放进项目内的 `.cache/torch/hub/checkpoints/`。

```powershell
& $msillmPython scripts/msillm_compress.py --dataset data/kodak --output experiments/msillm_kodak --qualities 3,4,5,6 --torch-hub-dir .cache/torch/hub

foreach ($quality in 3,4,5,6) {
    .\.venv\Scripts\python.exe scripts/evaluate.py --experiment "experiments/msillm_kodak/quality_$quality" --dataset data/kodak
    if ($LASTEXITCODE -ne 0) { throw "MS-ILLM q$quality evaluation failed." }
}

.\.venv\Scripts\python.exe scripts/plot_rd_curve.py --results results/metrics.csv --dataset kodak
```

MS-ILLM 的 bpp 按完整 MSI1 文件计入，包括两路熵编码数据、文件头及解码元数据。解码需要同质量点的模型权重。MSI1 使用 Python pickle，解码时只读取自己生成的码流。Kodak 全集有 24 张图，FID 用作流程检查。

---

## 换机或重建主环境

[GitHub 仓库](https://github.com/asukaO-O/image-compression-test) · 已有本地项目时跳过克隆。

```powershell
git clone git@github.com:asukaO-O/image-compression-test.git
cd image-compression-test
```

### 创建 Python 环境

Windows PowerShell：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PowerShell 不允许执行激活脚本时，可以始终显式调用：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_environment.py
```

如果 `compressai` 在 Windows 上编译失败，先安装 Visual Studio 2022 Build Tools（勾选“使用 C++ 的桌面开发”），然后：

```powershell
.\scripts\build_compressai_windows.bat
pip install -r requirements.txt
```

### 检查环境

```powershell
python scripts/check_environment.py
```

看到 `Environment check passed.` 即可。

### 准备数据

**Kodak 已经随仓库提交**，克隆后直接位于 `data/kodak/`，共 24 张，约 15 MB。

**CLIC2020 test 共 428 张、约 1.6 GB，不放在 Git 普通历史里**（两个官方 zip 分别约 722 MB 和 892 MB，超过 GitHub 单文件 100 MB 限制，而且 1.6 GB 会让 clone 很慢）。第一次使用需要下载：

```powershell
python scripts/prepare_dataset.py --dataset clic2020 --download-clic
```

脚本支持并行分块和断点续传；如果中断，重新执行同一条命令即可。也可以使用本地 zip：

```powershell
python scripts/prepare_dataset.py --dataset clic2020 `
  --archive D:\downloads\CLIC2020Mobile_test.zip `
  --archive D:\downloads\CLIC2020Professional_test.zip
```

校验：

```powershell
# 只有 Kodak 时
python scripts/check_dataset.py --allow-missing

# Kodak + CLIC 都准备好后
python scripts/check_dataset.py
```

## 数据说明：哪些在仓库里，哪些不在

| 数据 | 是否提交 Git | 位置/获取方式 |
|---|---|---|
| Kodak 24 张 | **是**，约 15 MB | 克隆后直接在 `data/kodak/` |
| CLIC2020 test 428 张 | 否，约 1.6 GB | 运行 `prepare_dataset.py --dataset clic2020 --download-clic` |
| CLIC 官方 zip | 否，单文件 >100 MB | 下载后放在 `data/clic2020/_downloads/`，不提交 |
| 论文模型权重 | 否 | 由各论文仓库自行下载 |
| 实验码流/重建图 | 否 | `experiments/` |
| 汇总指标/RD 曲线 | 是，小文件 | `results/metrics.*`、`results/rd_curves/` |

为什么 CLIC 不直接上传：

1. GitHub 普通 Git 对单个文件有 100 MB 限制，两个官方 zip 都超限；
2. 428 张原图约 1.6 GB，直接放进 Git 历史会拖慢换机时的克隆速度；
3. Git LFS 免费额度通常只有 1 GB，也不够完整 test set。

`configs/dataset_manifest.json` 记录了官方压缩包的 SHA256、字节数和实际图像数量，下载后可核对。本机已保留 428 张解压图，原始 ZIP 已清理。

数据协议详见 [docs/dataset_protocol.md](docs/dataset_protocol.md)。

---

## 环境说明

锁定版本见 `requirements.txt`，完整快照见 `requirements.lock.txt`。参考环境：

- Python 3.12.10
- NumPy 1.26.4
- PyTorch 2.15.0（CPU wheel）
- torchvision 0.29.2
- CompressAI 1.2.8
- lpips 0.1.4
- DISTS-pytorch 0.1
- pytorch-fid 0.3.0
- BPG 0.9.8

### CPU 与 CUDA

本仓库的 `.venv` 是 **CPU 参考环境**，用于减少不同批次实验之间的环境差异。

- 论文模型可以在自己的 CUDA 环境里跑推理；
- 把重建图和真实码流交给本仓库评测；
- 不要为了跑某个模型，直接把不同版本的 PyTorch/NumPy 装进评测 `.venv`，否则指标可能漂移。

当前机器有 4 GB 显存的 RTX 3050；如果要跑大模型，显存可能不够，建议调小 batch/crop，或使用 CPU。

### Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/check_environment.py
```

`compressai` 需要 C++ 编译器：

- Ubuntu/Debian：`sudo apt install build-essential`
- macOS：`xcode-select --install`

BPG 需要系统安装 `bpgenc`/`bpgdec` 并放在 `PATH`；Windows 用 `scripts/install_bpg.py` 自动下载。

---

## 接入论文模型

### 先分清两个环境

| 环境 | 用途 | 依赖 |
|---|---|---|
| 本仓库 `.venv` | 统一评测 | 固定版本，不要随意改 |
| 论文自己的环境 | 跑模型、编码/解码 | 论文要求什么就装什么 |

推荐流程：

```text
论文环境：跑模型 → 输出 reconstructions/ 和 bitstreams/
本仓库环境：读取这两个目录 → 计算 PSNR/LPIPS/DISTS/FID/bpp
```

### 论文代码需要输出什么

最少需要：

```text
reconstructions/
├── kodim01.png
├── kodim02.png
└── ...

bitstreams/            # 可选，但没有它就不能算合规 bpp
├── kodim01.bin
├── kodim02.bin
└── ...
```

要求：

- 文件名 stem 必须与数据集一致（Kodak 是 `kodim01` … `kodim24`）；
- 重建图必须是 RGB、8-bit PNG，尺寸与原图完全一致；
- 不要 resize、crop 或转颜色空间；
- 码流文件必须是解码器实际需要的完整字节；如果模型需要多条流或辅助信息，请打包成一个自描述容器，并把容器头计入 bpp。

### 最快路径：`evaluate_external.py`

假设论文代码输出：

```text
D:\paper\results\kodak\recon\kodim01.png ...
D:\paper\results\kodak\bitstreams\kodim01.bin ...
```

回到本仓库，激活 `.venv`，执行：

```powershell
python scripts/evaluate_external.py `
  --name mycodec_kodak_q1 `
  --dataset kodak `
  --reconstructions D:\paper\results\kodak\recon `
  --bitstreams D:\paper\results\kodak\bitstreams `
  --codec mycodec `
  --quality 1
```

输出：

```text
results/mycodec_kodak_q1/per_image.csv
results/mycodec_kodak_q1/summary.json
results/metrics.csv          # 自动追加/更新这一行
```

如果论文代码只输出重建图、没有码流：

```powershell
python scripts/evaluate_external.py `
  --name mycodec_kodak_q1 `
  --dataset kodak `
  --reconstructions D:\paper\results\kodak\recon `
  --codec mycodec `
  --quality 1
```

这时会计算 PSNR/LPIPS/DISTS/FID，但 **bpp 为空**，因为协议要求真实码流，不能拿熵估计代替。要做完整压缩评测，必须回到论文代码里导出真实码流。

在 CLIC 上评测：

```powershell
python scripts/evaluate_external.py `
  --name mycodec_clic_q1 `
  --dataset clic2020_test `
  --reconstructions D:\paper\results\clic\recon `
  --bitstreams D:\paper\results\clic\bitstreams `
  --codec mycodec `
  --quality 1
```

### 完整路径：标准 experiment 目录 + `evaluate.py`

沿用基线目录格式时，文件按以下结构存放。

```text
experiments/mycodec/quality_1/
├── bitstreams/
│   └── kodim01.bin
├── reconstructions/
│   └── kodim01.png
└── metadata/
    └── kodim01.json
```

`metadata/kodim01.json` 最小示例：

```json
{
  "experiment": "mycodec",
  "run_name": "mycodec_q1",
  "dataset": "kodak",
  "codec": "mycodec",
  "codec_version": "paper-commit",
  "quality": 1,
  "image": "kodim01.png",
  "width": 768,
  "height": 512,
  "bitstream_file": "experiments/mycodec/quality_1/bitstreams/kodim01.bin",
  "bitstream_bytes": 123456,
  "bpp": 2.51,
  "protocol_version": "2026-12-05.1",
  "model_weights_sha256": "..."
}
```

然后：

```powershell
python scripts/evaluate.py `
  --experiment experiments/mycodec/quality_1 `
  --dataset data/kodak
```

注意：`evaluate.py` 会重新读取真实码流文件大小计算 bpp，不会盲信 metadata 里的 `bpp`。

### 推荐路径：在 `models/` 写适配器

如果论文代码依赖与本仓库兼容，可以继承 `models/base.py` 的 `BaseCodec`：

```python
from models.base import BaseCodec, CompressedImage

class MyCodec(BaseCodec):
    name = "mycodec"

    def compress(self, image_path):
        # 1) 用论文模型编码，得到真实码流 bytes
        # 2) 解码得到 HxWx3 uint8 RGB
        return CompressedImage(
            bitstream=bitstream_bytes,
            reconstruction=reconstruction,
            metadata={
                "codec": self.name,
                "codec_version": "paper-commit",
                "quality": self.quality,
                "model_weights_sha256": "...",
            },
        )
```

在 `models/__init__.py` 注册后，用配置文件驱动：

```powershell
python scripts/run_compression.py --config configs/experiments/mycodec.yaml
python scripts/evaluate.py --experiment experiments/mycodec/quality_1 --dataset data/kodak
```

更详细的接入约定见 [docs/model_integration.md](docs/model_integration.md)。

### 接入前检查清单

- [ ] 重建图文件名 stem 与数据集一致；
- [ ] 重建图是 RGB uint8 PNG，宽高与原图一致；
- [ ] 码流是解码器实际需要的完整字节；
- [ ] 多条 latent 流/辅助信息全部计入 bpp；
- [ ] 记录了论文仓库 URL、commit、模型权重 SHA256；
- [ ] 记录了 PyTorch/CUDA/设备；
- [ ] 用 `evaluate_external.py` 或 `evaluate.py` 能重复跑出相同数字。

---

## 本地文件与 Git 记录

日常使用 `main`。提交前用 `git status --short` 和 `git diff --cached --stat` 检查文件范围。

**不要提交**：

- `.venv/` 和 `.venv-msillm/`；
- `data/clic2020/test/`、`data/clic2020/_downloads/`；
- `experiments/` 下的码流、重建图、metadata；
- `tools/` 下的 BPG 二进制；
- 模型权重（`*.pt`、`*.pth`、`*.ckpt`、`*.onnx`）。

**会提交**：

- 代码、配置、文档、测试；
- Kodak 24 张图（15 MB）；
- `configs/dataset_manifest.json`；
- `results/metrics.csv`、`results/metrics.json`、`results/rd_curves/*.png`。

---

## 常见问题

### `compressai` 编译报 “Microsoft Visual C++ 14.0 or greater is required”

安装 Visual Studio 2022 Build Tools 的 C++ 工作负载，然后：

```powershell
.\scripts\build_compressai_windows.bat
pip install -r requirements.txt
```

### `bpgenc not found`

```powershell
python scripts/install_bpg.py
```

或把 `bpgenc`/`bpgdec` 放到 `PATH`。

### CLIC 下载很慢或中断

脚本支持并行分块和断点续传，重新执行同一条命令即可：

```powershell
python scripts/prepare_dataset.py --dataset clic2020 --download-clic --connections 8
```

如果官方源持续不稳定，可以用下载工具拿到两个 zip，再用 `--archive`。

### FID 很慢或结果不稳定

- FID 每次都要加载 InceptionV3；
- Kodak 24 张图的 FID 只能做 sanity check；
- 快速测试用 `--limit`，脚本会自动跳过 FID；
- 稳健的集合级结论用 CLIC2020 test 428 张。

### 原图与重建图尺寸不一致

评测会直接报错，不会静默 resize。检查论文代码是否做了 padding/crop，并确保输出回到原图尺寸。

### 我只想算 PSNR/LPIPS/DISTS，不想算 FID

```powershell
python scripts/evaluate_external.py ... --metrics psnr,lpips,dists
```

或对 `evaluate.py` 使用 `--metrics psnr,lpips,dists`。

### 可以让论文模型用 GPU 吗

可以，但建议在论文自己的 CUDA 环境里跑推理；本仓库评测环境保持 CPU 参考。这样指标最稳定。

---

## 代码目录

| 目录 | 用途 |
|---|---|
| `external_prior/` | 个人预实验，包括建库、检索、编码、复解和结果分析 |
| `baselines/cod/` | CoD 上游复现与对照 |
| `models/` | 压缩器适配与码流读写 |
| `evaluation/` | 统一计算指标 |
| `scripts/` | 数据检查、基线运行、评测与绘图 |
| `configs/` | 数据集、实验和指标配置 |
| `tests/` | 自动化测试 |

## MITNC-1.0 协议

本项目原创代码与文档采用 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE)，标识符为 `LicenseRef-MITNC-1.0`。协议对 Anthropic 及条款列明的相关主体设有限制。第三方源码、模型权重、数据集及图片遵循各自许可。
