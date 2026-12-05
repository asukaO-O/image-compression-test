# Generative Image Compression — Shared Research Repository

本仓库是四人小组的**统一实验与评测平台**起始模板。第一天先完成仓库结构、Python 环境和数据集路径约定；压缩器与指标实现将在后续工作日逐步加入。

## 1. 环境约定

- 建议 Python 3.10 或 3.11；四位成员使用同一主次版本。
- 每位成员在本地创建独立 `.venv`，不要把虚拟环境提交到 Git。
- PyTorch / CUDA 暂不在基础依赖中锁死：先确认组内显卡、驱动和 CUDA 组合，再统一安装对应版本。
- 基础依赖由 `requirements.txt` 管理。

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/check_environment.py
```

如果 PowerShell 禁止执行激活脚本，可以直接调用：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_environment.py
```

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/check_environment.py
```

## 2. 数据集目录约定

将数据集放在以下位置，数据本身不提交到 Git：

```text
data/
├── kodak/
│   ├── kodim01.png
│   ├── kodim02.png
│   └── ...
└── clic2020/
    └── test/
        └── ...
```

CLIC2020 的官方发布包可能存在不同目录层级。不要为了符合模板而随意改动原始文件；可以在 `configs/dataset.yaml` 中调整路径。

完成数据集放置后运行：

```bash
python scripts/check_dataset.py
```

也可以指定路径：

```bash
python scripts/check_dataset.py --kodak data/kodak --clic data/clic2020/test
```

## 3. 统一命名与实验产物约定

- 原始图像：保持数据集原始文件名，不重新编号。
- 每次实验：使用 `数据集_方法_质量参数_日期或实验编号` 的唯一名称。
- 每张图像的码流、重建图和元数据使用相同 stem，例如 `kodim01.bin`、`kodim01.png`、`kodim01.json`。
- `bitstreams/` 保存真实可解码码流；`reconstructions/` 保存解码图；`metadata/` 保存编码配置和实际文件字节数。
- 结果文件记录 Git commit、配置文件、软件版本和评测协议版本。

建议实验输出布局：

```text
experiments/
└── kodak_bpg_q30_run001/
    ├── bitstreams/
    ├── reconstructions/
    └── metadata/
```

## 4. Git 协作

首次初始化：

```bash
git init
git add .
git commit -m "Initialize shared evaluation repository"
```

创建 GitHub 空仓库后，再添加远程地址：

```bash
git remote add origin https://github.com/<组织或用户名>/<仓库名>.git
git branch -M main
git push -u origin main
```

建议约定：
- `main`：稳定版本，只合并已检查的代码。
- `dev`：集成分支。
- `feature/<功能>`：个人功能分支，通过 Pull Request 合并。
- 不提交数据集、模型权重、码流、重建结果和虚拟环境。

## 5. 第一日验收

- [ ] 四位成员都能创建并激活虚拟环境
- [ ] `pip install -r requirements.txt` 成功
- [ ] `python scripts/check_environment.py` 成功
- [ ] 仓库目录结构一致
- [ ] 明确 Kodak 与 CLIC2020 的本地存放位置
- [ ] `.gitignore` 能排除数据、权重、实验产物和 `.venv`

## 6. 重要约定（先写下来，后续再实现）

指标计算前，组内必须共同确定：
1. 图像统一使用 RGB 还是其他颜色空间；
2. PSNR 的动态范围（0–255 或 0–1）；
3. LPIPS、DISTS 的模型版本、权重和输入归一化；
4. FID 的特征提取器、预处理和数据集样本范围；
5. bpp 是否包含所有解码所需辅助信息，以及文件头/容器开销的统计边界。

这些约定暂时记录在 `docs/metric_protocol.md`，不要由各成员自行决定。
