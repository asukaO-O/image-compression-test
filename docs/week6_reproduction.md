# 方向 A · 公共评测与基线对照

[外部纹理预实验](../external_prior/README.md)读取 MS-ILLM q3 实际基础流，使用自己的辅助流计费和评测入口。[CoD 多码率复现](../baselines/cod/README.md)需要独立准备 GenCodec。下面的公共评测适用于单个完整码流，不能仅用 .txp 代替基础流和辅助流合计。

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

只测 CoD 时执行 `& $py -m unittest discover -s baselines/cod -v`。报告输出路径应使用新目录。

基线汇总命令读取已有的 12 份 Kodak 逐图结果和对应码流，检查图名、数量、协议、字节数，生成曲线和 5 张对照图。需要本机有完整 experiments 和逐图结果。默认以目标图实际 bpp 为分母，允许相对差 10%，每种方法选最近质量点。优先选择匹配方法最多、最大偏差最小的图片。matches.csv 记录偏差。筛选所得样例仅用于观察，平均分仍覆盖全部图。Kodak 的 FID 仅供流程检查。

## 统一输入格式和合图

每个实验根目录按整数点号分子目录。以点号 3 的 Kodak 图片为例，放置 `3/reconstructions/kodim01.png` 和 `3/bitstreams/kodim01.bin`。码流扩展名可以变化，每图一个独立解码所需的完整文件，包含边信息。原图、重建图、码流的文件主名应一一对应。保留原图分辨率。只有重建图时使用 `--quality-only`，bpp 留空。小样本使用 `--limit N`，目录仅放按文件名排序的前 N 张。完整 Kodak 和 CLIC2020 test 分开跑。

使用 `--series` 指定方法、点号和目录。仅在已经准备好完整码流和重建图时运行。

~~~powershell
& $py scripts/study_report.py --baselines --series cod_one_step 1,2,3 experiments/export/cod --output results/kodak_joint
~~~

论文对照用 --paper 文件.csv，至少提供 dataset,codec,quality 和一个同名指标列（bpp_mean、psnr_mean、lpips_mean、dists_mean、fid）。按完全相同的点号关联，差值按实测减论文计算。先核对测试集、原图尺寸、码流统计边界和 FID 分块方式。可附 source、resolution、notes 等列保留出处和差异解释。
