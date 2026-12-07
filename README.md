# Generative Image Compression — 共享评测仓库

这是四人学习小组 **Week 1** 的统一实验与评测平台。目标不是先训练一个新模型，而是先做到：

> 同一组原图、同一个重建目录或码流目录，任何组员用同一条命令，得到一致且可解释的 PSNR、LPIPS、DISTS、FID 和 bpp。

仓库把“产生码流/重建图的压缩器”和“计算指标的评测器”分离：

- `models/`：BPG、CompressAI 学习型基线的适配层，负责编码/解码并产生真实码流。
- `evaluation/`：只根据原图、重建图、码流文件计算指标，不关心图像由哪个模型产生。
- `scripts/`：统一命令行入口。
- `configs/`：数据集、指标和实验配置。
- `docs/`：评测协议、数据协议、实验日志和 Week 1 验收清单。
- `experiments/`：本地实验产物（码流、重建图、元数据），不提交 Git。
- `results/`：汇总指标和 RD 曲线；只提交小的 `metrics.csv`、`metrics.json` 和曲线图。

## 1. 当前状态

Week 1 代码仓库部分：

- [x] Python 3.12 虚拟环境与固定版本依赖
- [x] Kodak 24 张图准备、校验与 SHA256 manifest
- [x] CLIC2020 test 准备脚本（官方 mobile + professional 两个压缩包，支持并行分块与断点续传）
- [x] CLIC2020 test 428 张图本地就绪（178 mobile + 250 professional，完整性校验通过）
- [x] PSNR、LPIPS、DISTS、FID、bpp 实现
- [x] BPG 0.9.8 传统编码器适配与参考 RD 曲线
- [x] CompressAI `bmshj2018-hyperprior` 学习型基线
- [x] 统一压缩/评测/绘图/一致性比较命令
- [ ] 四人交叉验收（Day 7，需要组内每人跑同一命令并比较数字）
- [ ] 四篇核心论文的阅读笔记与数据流图（属于个人/小组文档，不在本代码仓库中代替）

具体验收项见 [docs/week1_checklist.md](docs/week1_checklist.md)。

## 2. 环境安装

固定版本见 `requirements.txt`；完整锁定快照见 `requirements.lock.txt`。参考环境是 **Python 3.12.10 + CPU PyTorch**，这样不同成员的数字最容易一致。

### Windows PowerShell

```powershell
cd "D:\桌面\码\generative_image_compression\project1"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/check_environment.py
```

如果 PowerShell 不允许执行激活脚本，可以始终显式调用虚拟环境里的解释器：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_environment.py
```

### CompressAI 在 Windows 上的编译

`compressai` 包含 C++ 熵编码扩展，Windows 上需要 MSVC。先安装 **Visual Studio 2022 Build Tools**，勾选 “使用 C++ 的桌面开发”。如果 `pip install -r requirements.txt` 在编译 `compressai` 时失败，运行：

```powershell
.\scripts\build_compressai_windows.bat
```

然后重新执行：

```powershell
pip install -r requirements.txt
```

该批处理会：

1. 查找 `vcvars64.bat`；
2. 设置 `DISTUTILS_USE_SDK=1` / `MSSdk=1`；
3. 用项目 `.venv` 编译并安装 `compressai==1.2.8`。

Linux/macOS 需要 `build-essential` / Xcode Command Line Tools，然后直接 `pip install -r requirements.txt`。

### CPU 与 CUDA

当前锁定环境是 CPU 版 PyTorch（`torch==2.15.0+cpu`）。Week 1 的评测在 CPU 上完全可以完成。若要用 GPU：

```powershell
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu128
```

并在实验配置里把 `device` 改为 `cuda`。注意：GPU 与 CPU 的 LPIPS/DISTS 可能有微小浮点差异；跨成员比较时应统一设备，或使用 `scripts/compare_metrics.py` 的容差。

## 3. 数据集准备

数据本身不进入 Git；`configs/dataset_manifest.json` 会记录来源、数量、宽高、字节数和 SHA256。

### Kodak

```powershell
python scripts/prepare_dataset.py --dataset kodak
python scripts/check_dataset.py
```

Kodak 固定 24 张图，保存在 `data/kodak/`，文件名保持 `kodim01.png` … `kodim24.png`。

### CLIC2020 test

完整 test split 由官方两个压缩包组成，合计约 1.6 GB、428 张图：

```powershell
python scripts/prepare_dataset.py --dataset clic2020 --download-clic
```

也可以使用已经下载好的本地 zip：

```powershell
python scripts/prepare_dataset.py --dataset clic2020 `
  --archive D:\downloads\CLIC2020Mobile_test.zip `
  --archive D:\downloads\CLIC2020Professional_test.zip
```

更完整的来源、split 和完整性约定见 [docs/dataset_protocol.md](docs/dataset_protocol.md)。

## 4. BPG 安装

```powershell
python scripts/install_bpg.py
```

脚本会从 BPG 官方站点下载 `bpg-0.9.8-win64.zip` 到 `tools/bpg/`（该目录被 Git 忽略）。Linux/macOS 请安装 `bpgenc`/`bpgdec` 并放到 `PATH`。

## 5. 一键复现 Week 1（Kodak）

```powershell
python scripts/reproduce_week1.py
```

它会按顺序执行：

1. 环境检查；
2. 准备 Kodak；
3. 安装 BPG；
4. BPG 4 个质量点 × 24 张图；
5. CompressAI Scale Hyperprior 4 个质量点 × 24 张图；
6. 逐实验计算 PSNR/LPIPS/DISTS/FID/bpp；
7. 汇总 `results/metrics.csv` 并画 RD 曲线。

快速冒烟测试（只跑 2 张图、只跑 BPG，并自动跳过 FID）：

```powershell
python scripts/reproduce_week1.py --limit 2 --skip-learned
```

只准备 CLIC、不跑 CLIC 实验：

```powershell
python scripts/reproduce_week1.py --prepare-clic --download-clic
```

常用选项：

| 选项 | 作用 |
|---|---|
| `--limit N` | 每个质量点只跑前 N 张图；评测自动跳过 FID，结果写入 `results_smoke/`，不覆盖正式 `results/` |
| `--overwrite` | 覆盖已有码流/重建图 |
| `--skip-bpg` | 不跑 BPG |
| `--skip-learned` | 不跑 CompressAI |
| `--skip-environment-check` | 跳过环境检查 |
| `--prepare-clic` | 额外准备 CLIC2020 test |
| `--download-clic` | 与 `--prepare-clic` 搭配，下载 1.6 GB 官方压缩包 |

## 6. 分步命令

```powershell
# 1) 压缩：产生真实码流、重建图和 metadata
python scripts/run_compression.py --config configs/experiments/bpg.yaml
python scripts/run_compression.py --config configs/experiments/compressai_hyperprior.yaml

# 2) 评测单个实验目录
python scripts/evaluate.py `
  --experiment experiments/bpg_kodak/quality_22 `
  --dataset data/kodak

# 3) 汇总并画 RD 曲线
python scripts/plot_rd_curve.py --results results/metrics.csv

# 4) 比较两位成员的逐图结果
python scripts/compare_metrics.py `
  --a results/bpg_kodak_q22/per_image.csv `
  --b D:\path\to\another_member\per_image.csv
```

`evaluate.py` 默认计算 PSNR、LPIPS、DISTS 和 FID；bpp 始终按真实文件大小计算。若只想要逐图指标，可加 `--metrics psnr,lpips,dists` 跳过 FID。

接入从论文仓库拉下来的算法代码前，先阅读 [docs/model_integration.md](docs/model_integration.md)：核心是算法环境与评测环境分离，并把真实码流、重建图和 metadata 整理成统一目录。

## 7. 输出结构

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

每个 metadata JSON 至少记录：图像、宽高、codec、quality、真实码流字节数、bpp、编码/解码命令或模型标识、软件版本。每个 `experiment.json` 还记录 Git commit、配置快照、设备与运行时间。

## 8. 评测协议摘要

完整协议见 [docs/metric_protocol.md](docs/metric_protocol.md)。关键约定：

- RGB、`uint8`、`[0,255]`；不 resize、不 crop，原图与重建图必须同尺寸。
- PSNR：`data_range=255`，逐图计算后取算术平均。
- LPIPS：`lpips==0.1.4`，AlexNet，输入 `[-1,1]`。
- DISTS：`DISTS-pytorch==0.1`，VGG16，输入 `[0,1]`。
- FID：`pytorch-fid==0.3.0`，InceptionV3 pool3 2048 维，集合级指标。
- bpp：`8 × 真实码流文件字节数 / (原图 W × H)`；容器头、JSON 元数据、padding 后的像素都计入码流。
- 不使用熵模型估计值替代真实码流大小。

## 9. 目录结构

```text
project1/
├── README.md
├── CLAUDE.md
├── requirements.txt
├── requirements.lock.txt
├── environment.yml
├── .gitignore
├── configs/
│   ├── dataset.yaml
│   ├── metrics.yaml
│   ├── dataset_manifest.json
│   └── experiments/
│       ├── bpg.yaml
│       └── compressai_hyperprior.yaml
├── data/                      # 本地数据，不提交
├── models/
│   ├── base.py
│   ├── bpg.py
│   ├── compressai_codec.py
│   └── bitstream.py
├── evaluation/
│   ├── psnr.py
│   ├── lpips.py
│   ├── dists.py
│   ├── fid.py
│   ├── bpp.py
│   ├── image_utils.py
│   ├── torch_utils.py
│   └── environment.py
├── scripts/
│   ├── prepare_dataset.py
│   ├── check_dataset.py
│   ├── check_environment.py
│   ├── install_bpg.py
│   ├── build_compressai_windows.bat
│   ├── run_compression.py
│   ├── evaluate.py
│   ├── plot_rd_curve.py
│   ├── compare_metrics.py
│   └── reproduce_week1.py
├── tests/
│   └── test_metrics.py
├── experiments/               # 本地实验产物，不提交
├── results/                   # 只提交汇总和曲线
├── tools/                     # BPG 二进制，不提交
└── docs/
    ├── metric_protocol.md
    ├── dataset_protocol.md
    ├── experiment_log.md
    └── week1_checklist.md
```

## 10. 测试

```powershell
python -m unittest discover -s tests -v
```

测试覆盖 PSNR 已知值、bpp 公式、GIC1 容器往返与截断检测、PNG 读写。

## 11. Git 协作

建议分支：

- `main`：稳定、经过验证的版本；
- `dev`：日常集成分支；
- `feature/<name>`：个人功能分支，通过 Pull Request 合并。

提交前确认 Git 身份是本人：

```powershell
git config user.name
git config user.email
```

不要提交：

- `data/` 下的数据集；
- `experiments/` 下的码流、重建图、metadata；
- `tools/` 下的 BPG 二进制；
- `.venv/`、模型权重、缓存。

## 12. 常见问题

### `compressai` 编译时报 “Microsoft Visual C++ 14.0 or greater is required”

安装 Visual Studio 2022 Build Tools 的 C++ 工作负载，然后运行：

```powershell
.\scripts\build_compressai_windows.bat
```

### `bpgenc not found`

```powershell
python scripts/install_bpg.py
```

或把 `bpgenc`/`bpgdec` 放到 `PATH`。

### FID 很慢或结果不稳定

- FID 每次都要加载 InceptionV3；24 张 Kodak 图的 FID 方差很大，只适合做 sanity check。
- 快速冒烟测试用 `--limit`，评测脚本会自动跳过 FID。
- 想要稳健的集合级结论，使用完整 CLIC2020 test（428 张）。

### 学习型基线很慢

默认是 CPU 参考环境；24 张 Kodak × 4 个质量点通常几分钟量级。若要 GPU，按第 2 节切换 torch 并在配置中设置 `device: cuda`，同时记录设备。

### 结果和别人不一致

先运行：

```powershell
python scripts/compare_metrics.py --a ... --b ...
```

依次核对 Git commit、模型权重/质量点、设备、预处理和 bpp 容器边界。协议版本记录在每份 `summary.json` 中。
