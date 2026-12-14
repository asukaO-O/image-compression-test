# C · 实时压缩和速度基准

在项目根目录运行。run.py 调用上游批量推理，benchmark_codec.py 单独测量常驻内存的模型，report.py 关联同一批图的速度和质量。

## 上游模型

- [CoD-Lite](https://huggingface.co/zhaoyangjia/CoD_Lite) 使用 [GenCodec](https://github.com/microsoft/GenCodec) 的 CoD_Lite 子目录。把模型卡列出的 .pt 和 .yaml 放在 CoD_Lite/pretrained/CoD_Lite/。点号 1、2、3 对应标称 0.0039、0.0312、0.1250 bpp。
- [DiT-IC](https://github.com/Eric-qi/DiT-IC) 使用合并 LoRA 的权重和 configs/inference_merge.yaml。
- [AEIC](https://github.com/LuizScarlet/AEIC) 需要 SD-Turbo、SE 或 ME 权重、halfDecoder 和上游 C++ 熵编码扩展。ME 使用 aeic_me 子命令。
- [SODEC](https://github.com/zhengchen1999/SODEC) 的权重可用性待确认。

只安装所选模型的环境。以下命令预览参数，执行时用 --python 指定对应 Python 绝对路径并去掉 --dry-run。--quality 给当前检查点指定输出点号。--output 可更改推理输出根目录。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py directions/c_speed/run.py cod_lite --repo tools/GenCodec --points 1 2 3 --dry-run
& $py directions/c_speed/run.py dit_ic --repo tools/DiT-IC --checkpoint weights/q3_merge_ema.pt --quality 3 --dry-run
& $py directions/c_speed/run.py aeic_se --repo tools/AEIC --sd weights/sd-turbo --checkpoint weights/AEIC_SE_ft2.pkl --decoder weights/halfDecoder.ckpt --dry-run
& $py -m unittest discover -s directions/c_speed -v
~~~

核实输出符合[公共格式](../../docs/week6_reproduction.md)后，运行质量评测。没有 benchmark.json 的点只生成质量报告。

~~~powershell
& $py directions/c_speed/report.py --series cod_lite 1,2,3 experiments/papers/kodak/cod_lite --output results/c_lite
~~~

## 同机测速

~~~powershell
& $py directions/c_speed/benchmark_codec.py --quality 3 --limit 2 --output experiments/check/hyperprior/3
& .\.venv-msillm\Scripts\python.exe directions/c_speed/benchmark_codec.py --factory msillm --quality 4 --limit 2 --output experiments/check/msillm/4
& $py directions/c_speed/report.py --series hyperprior 3 experiments/check/hyperprior --series msillm 4 experiments/check/msillm --limit 2 --output results_smoke/check
~~~

正式测试在同一 GPU 上串行执行，用 --device cuda:0，去掉 --limit。每种尺寸预热一次，每图重复三次取中位数，再按硬件、分辨率和预热重复设置分别汇总。编码含封装，解码含解包，排除模型加载、磁盘读写与 PNG 转换。显存取 PyTorch 峰值已分配字节数，CPU 留空。speed.csv 同时记录依赖版本及参数量。与论文比较需对齐批量、硬件、尺寸和测量范围。

扩展模型用 --factory 包名.模块名:函数名，模块应在论文环境可导入。函数接收 (quality, device)，返回 (model, encode, decode)。model 应覆盖全部参与推理的参数。encode 接收 [1,3,H,W] 的 [0,1] RGB 张量，返回完整 bytes。decode 只接收这些 bytes 并返回同尺寸同范围张量。上游批处理脚本耗时包含加载开销，不能当单图解码延迟。
