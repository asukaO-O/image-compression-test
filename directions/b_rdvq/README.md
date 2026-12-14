# B · RDVQ 率失真与码本分析

在项目根目录运行。准备 [RDVQ](https://github.com/CVL-UESTC/RDVQ) 的 Bash 环境和预训练权重。实际推理时先激活上游 Python 环境，让 test_real.sh 继承该环境。Windows 下可在 WSL 的 Linux 环境内准备依赖并使用 Linux 路径。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
git clone https://github.com/CVL-UESTC/RDVQ.git tools/RDVQ
& $py directions/b_rdvq/run.py --repo tools/RDVQ --checkpoint weights/rdvq.pt --slices 1 2 4 --dry-run
& $py -m unittest discover -s directions/b_rdvq -v
~~~

去掉 --dry-run 执行。--slices 表示传输的切片数。默认日志在 experiments/papers/kodak/rdvq/ 下。--output 仅更改日志根目录。模型输出位置由上游脚本管理。切换到 CLIC2020 时，推理和报告都加 --dataset clic2020_test。

## 评测与统计

按[公共格式](../../docs/week6_reproduction.md)导出重建图和完整码流。每个切片数单独建目录。仅有重建图时加 --quality-only，论文工具的 payload bpp 另行记录。

~~~powershell
& $py directions/b_rdvq/report.py --input experiments/export/rdvq --slices 1 2 4 --output results/b_quality
& $py directions/b_rdvq/report.py --input experiments/export/rdvq --slices 1 2 4 --codebook-size 1024 --output results/b_entropy
~~~

第二条命令还需上游导出离散索引。例如切片数为 2 的第一张图放在 experiments/export/rdvq/2/indices/kodim01.npy。每图一个整型数组，剔除 padding，索引从 0 开始。1024 仅为示例，按实际分词器填写。多码本分别导出、分别统计。输出包含频数、概率、使用率、困惑度和零阶经验熵（bit/符号）。若要检验码率损失的影响，需要比较同训练条件下开关码率项的模型。
