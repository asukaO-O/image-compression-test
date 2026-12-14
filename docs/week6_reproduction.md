# 第 6–7 周 · 选择方向与公共评测

每个方向都有独立的 `run.py`、`report.py`、测试和说明。选定方向后，保留项目公共部分和对应的一个子目录即可。比如只做 B 时，可以移走 `directions/a_cod`、`directions/c_speed` 和 `directions/d_arpc`。无需编辑配置、导入列表或测试清单。保留原来的目录层级，以便脚本定位仓库根目录。

| 研究方向 | 推理入口 | 本方向的评测与示例 |
|---|---|---|
| A · 生成先验 | `directions/a_cod/run.py` | [CoD 多码率和相近码率对照](../directions/a_cod/README.md) |
| B · 向量量化 | `directions/b_rdvq/run.py` | [RDVQ 切片和码本分布](../directions/b_rdvq/README.md) |
| C · 实时化 | `directions/c_speed/run.py` | [编解码测速、参数量和峰值显存](../directions/c_speed/README.md) |
| D · 渐进式编码 | `directions/d_arpc/run.py` | [ARPC Demo 和阶段图](../directions/d_arpc/README.md) |

## 选定方向后单独导出

在完整仓库根目录运行以下命令。以 B 为例，其他方向把 b_rdvq 换成 a_cod、c_speed 或 d_arpc。

~~~powershell
.\.venv\Scripts\python.exe scripts/export_direction.py b_rdvq ..\rdvq_project
~~~

目标必须是仓库外的新目录。导出内容包括公共评测代码、配置、文档、测试和所选方向。原项目可继续用于小组汇总。单方向项目可复用原项目的 Python 解释器。数据集、上游仓库、模型权重和既有实验输出需单独准备。已有数据可以在新项目的 configs/dataset.yaml 中将 root 指向原始数据绝对路径。若要使用 --baselines，还需具备原有 experiments 和 results 中的基线数据。

## 报告的分工

同一批次的多个质量点共用一个评测进程，复用 LPIPS 和 DISTS 模型。每点保留 evaluations/<实验名>/per_image.csv 与 summary.json。汇总表统一写在报告根目录 metrics.csv。单独调用 scripts/evaluate_external.py 仍会生成自己的 CSV 和 JSON 汇总。

## 公共底座

在项目根目录运行。公共 `scripts/`、`evaluation/`、`configs/`、`models/` 和 `tests/` 提供统一协议、数据读取、基线和测试。主环境按仓库 README 安装。各论文的依赖、权重和上游源码按所选方向准备。上游命令经过本地预览测试，完整推理取决于相应仓库和权重。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py scripts/check_dataset.py
& $py -m unittest discover -s tests -v
& $py scripts/study_report.py --baselines --target msillm 4 --output results/kodak_review
```

测试会自动发现当前保留的方向。只测一个方向时，例如 B，执行 `& $py -m unittest discover -s directions/b_rdvq -v`。所有报告使用新的输出目录。

基线汇总命令读取已有的 12 份 Kodak 逐图结果和对应码流，检查图名、数量、协议、字节数，生成曲线和 5 张对照图。需要本机有完整 experiments 和逐图结果。默认以目标图实际 bpp 为分母，允许相对差 10%，每种方法选最近质量点。优先选择匹配方法最多、最大偏差最小的图片。matches.csv 记录偏差。筛选所得样例仅用于观察，平均分仍覆盖全部图。Kodak 的 FID 仅供流程检查。

## 统一输入格式和合图

每个实验根目录按整数点号分子目录。以点号 3 的 Kodak 图片为例，放置 `3/reconstructions/kodim01.png` 和 `3/bitstreams/kodim01.bin`。码流扩展名可以变化，每图一个独立解码所需的完整文件，包含边信息。原图、重建图、码流的文件主名应一一对应。保留原图分辨率。只有重建图时使用 `--quality-only`，bpp 留空。小样本使用 `--limit N`，目录仅放按文件名排序的前 N 张。完整 Kodak 和 CLIC2020 test 分开跑。

每个 `--series` 后依次给出方法名、逗号分隔的整数点号和导出根目录。下例假设三组均已导出完整码流。只保留有实际数据的行，单个方向也可与基线合图。

```powershell
& $py scripts/study_report.py --baselines `
  --series cod_one_step 1,2,3 experiments/export/cod `
  --series rdvq 1,2,4 experiments/export/rdvq `
  --series arpc 1,2,3 experiments/export/arpc `
  --output results/kodak_joint
```

论文对照用 --paper 文件.csv，至少提供 dataset,codec,quality 和一个同名指标列（bpp_mean、psnr_mean、lpips_mean、dists_mean、fid）。按完全相同的点号关联，差值按实测减论文计算。先核对测试集、原图尺寸、码流统计边界和 FID 分块方式。可附 source、resolution、notes 等列保留出处和差异解释。
