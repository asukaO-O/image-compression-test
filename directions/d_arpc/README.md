# D · ARPC 渐进式编码

在项目根目录运行。按 [ARPC](https://github.com/Joanna-0421/ARPC) 的说明准备环境、权重并在上游 demo.py 配置输入。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
git clone https://github.com/Joanna-0421/ARPC.git tools/ARPC
& $py directions/d_arpc/run.py --repo tools/ARPC --dry-run
& $py -m unittest discover -s directions/d_arpc -v
~~~

用 --python 指定 ARPC 环境解释器的绝对路径，去掉 --dry-run 运行 Demo。日志默认写到 experiments/papers/arpc/demo/run.log。--output 只控制日志根目录。原图、输出和传输尺度都由上游 Demo 决定。

## 阶段图与曲线

报告读取已经导出的各阶段结果。以 1、2、3 个尺度为例，分别放入 experiments/export/arpc/1/、2/、3/，每个点的 reconstructions/ 下按原图主名放重建图。需保持原分辨率。仅有重建图时运行第一条。具备各阶段的完整累计码流后运行第二条。

~~~powershell
& $py directions/d_arpc/report.py --input experiments/export/arpc --stages 1 2 3 --quality-only --count 5 --output results/d_stages
& $py directions/d_arpc/report.py --input experiments/export/arpc --stages 1 2 3 --baselines --output results/d_curves
~~~

每张拼图按尺度数从小到大排列，首列是原图。码流文件按[公共格式](../../docs/week6_reproduction.md)放入 bitstreams/。第 k 阶段统计恢复该阶段需要的全部字节，包括前面各尺度、必要文本和辅助信息。CLIC2020 test 使用 --dataset clic2020_test 并移除仅用于 Kodak 的 --baselines。
