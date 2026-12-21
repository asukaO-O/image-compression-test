# A · CoD 生成先验

独立的[外部纹理先验预实验](../../external_prior/README.md)使用冻结的 MS-ILLM q3，单独运行，无需下载 CoD。

在项目根目录运行。准备 [GenCodec](https://github.com/microsoft/GenCodec) 的 CoD 环境和[单步微调权重](https://huggingface.co/zhaoyangjia/CoD)。将 .pt 与 .yaml 放入上游的 CoD/pretrained/CoD/finetuned_one_step_cod/。三个点号 1、2、3 对应标称 0.0039、0.0312、0.1250 bpp。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
git clone https://github.com/microsoft/GenCodec.git tools/GenCodec
& $py baselines/cod/run.py --repo tools/GenCodec --points 1 2 3 --dry-run
& $py -m unittest discover -s baselines/cod -v
~~~

使用 --python 指定上游解释器绝对路径，去掉 --dry-run 执行。默认在 experiments/papers/kodak/cod/ 下按点号存放日志和重建图。切换数据集时，运行与报告都加 --dataset clic2020_test。使用 --output 自定义推理目录时，报告用 --input 指向它。

~~~powershell
& $py baselines/cod/report.py --points 1 2 3 --quality-only --output results/a_quality
~~~

官方单步 evaluate 入口的默认用途是导出重建图。若另有按[公共格式](../../docs/week6_reproduction.md)保存的完整码流，可以在全量 Kodak 上对比基线。以下示例以第 3 点为参照，按每张图实际 bpp 匹配。

~~~powershell
& $py baselines/cod/report.py --input experiments/export/cod --baselines --target cod_one_step 3 --tolerance 0.1 --count 5 --output results/a_matches
~~~

测试集内若没有落在容差范围的图，工具会报告无匹配。单步微调模型与基础扩散模型的结果应分开记录。
