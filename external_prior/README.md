# A 方向 · 从一条 5 位指令读懂外部纹理先验实验

目标是检验接收端已有的低码率重建能否帮助双方从同一份视觉库中取出有用细节。最终要比较每个额外比特能减少多少失真。这一轮只研究纹理代理，没有训练网络。所有命令都在 project1 根目录的 PowerShell 7 执行。

## 先认清两个入口

- 上层 [baselines/cod/run.py](../baselines/cod/run.py) 调用 CoD 上游代码，配套 [report.py](../baselines/cod/report.py) 用公共评测做多码率对照。单独准备 GenCodec 才需要它。
- 本目录 [run_experiment.py](run_experiment.py) 是你提出的外部纹理预实验，基础模型是冻结的 MS-ILLM q3。它负责建库、选参、编码和启动复解。没有加载 CoD，也不调用CoD 的 run.py。先学这条路径。

**本机已经完成第一轮。** 先读[正式报告](../experiments/external_prior_v1/full/report.md)，按下面的只读练习复现一个块，再看完整运行命令。已经有结果时不需要运行 prepare_dataset.py 或 resume_experiment.py。Git 默认忽略 experiments 中的产物，换电脑仅克隆仓库不会带走这批实验数据。

## 第一步　用已有文件确认实验规模

~~~powershell
Set-Location -LiteralPath 'D:\桌面\码\generative_image_compression\project1'
$d = 'external_prior'
$o = 'experiments/external_prior_v1'
$f = "$o/full"
$py = '.venv/Scripts/python.exe'
$ms = '.venv-msillm/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OPENBLAS_NUM_THREADS='2'
Import-Csv "$o/manifest.csv" | Group-Object split | Select-Object Name,Count
Import-Csv "$f/per_image.csv" | Group-Object group | Select-Object Name,Count
Import-Csv "$f/per_image.csv" | Where-Object image -eq kodim08 |
    Format-Table group,base_bytes,side_bytes,active,bpp,psnr,lpips,dists
Get-Content "$f/lambda.json"
~~~

manifest 里有 24 个 test、64 个 bank、8 个 val 和 356 个 unused。smoke 使用前两张参考图及前两张测试图，库大小 128。full 使用 4096 条库。正式表每张图有 10 行，分别为基础流 1 行、随机 3 个种子 × 2 个 λ、B2/B3/B4 各 1 行。因此是 240 行和 216 条辅助流。报告里的 B1 和 B1L 都是三个种子的图内均值。

## 第二步　按数据流阅读代码

| 顺序 | 打开的文件与函数 | 读入、计算和保存 |
|---|---|---|
| 1 | [prepare_dataset.py](prepare_dataset.py) 的 inspect、main | 枚举两套数据，核对哈希，筛查近重复，按种子 42 划分。写 manifest.csv 和 config.json。OUT 与 BASE 在此定义。 |
| 2 | [generate_previews.py](generate_previews.py) 的 process 与 [load_codec](../scripts/msillm_compress.py) | 在独立环境加载 q3。refs 模式编码并解码 CLIC，写 references/r00.bin 等配对文件。decode 模式从原项目 q3 的 bitstreams 读取 Kodak，写 base/kodim08.png 等基础解码缓存。 |
| 3 | [run_experiment.py](run_experiment.py) 的 pair、build 与 [texture_retrieval.py](texture_retrieval.py) 的 high、keys | 在参考图相同坐标提取低码率键与高频修正。64 张各取 64 个块，写 bank/keys.npy、values.npy 和 entries.csv。 |
| 4 | [run_experiment.py](run_experiment.py) 的 patches、select、validate | 在 8 张验证图枚举阈值。先固定候选，再测试每块的各个强度。按含头部和填充的字节数选 λ，写 validation.csv 与 lambda.json。 |
| 5 | [run_experiment.py](run_experiment.py) 的 encode、exhaustive 与 [exhaustive_search.c](exhaustive_search.c) | 对 Kodak 每张图计算候选与最优修正。普通候选由 NumPy 处理，C 程序通过 ctypes 做全库枚举。保存每图 npz、encoder.csv 和 streams/*.txp。 |
| 6 | [texture_retrieval.py](texture_retrieval.py) 的 pack、unpack、decode、render | 编码端打包，另一个 Python 进程解包并重算候选。decoded 保存重建，decoder.log 保存核验摘要。run_experiment.py 在子进程结束后才比较摘要。 |
| 7 | [evaluate_metrics.py](evaluate_metrics.py) | 从独立解码图计算真实字节、SSE、PSNR、LPIPS 和 DISTS。复用 evaluation 目录里的指标。生成 per_image.csv 与 base_points.csv。 |
| 8 | [analyze_results.py](analyze_results.py) 和 [compare_rates.py](compare_rates.py) | 统计均值、中位数、配对差及区间，做基础流逐图插值和敏感性分析，生成 matched.csv、summary.json、sensitivity.csv、曲线和裁图。 |
| 9 | [analyze_retrieval.py](analyze_retrieval.py) 和 [visualize_block_errors.py](visualize_block_errors.py) | 推算相同启用数下的最佳收益，观察块内 8×8 误差，输出 retrieval.csv、预算估计与局部误差图。 |
| 10 | [verify_results.py](verify_results.py) 与 [verify_decoding.py](verify_decoding.py) | 前者核对原始哈希与码率，每图另抽一块独立枚举。后者在临时工作目录仅放接收端所需文件，复解 24 个基础流和 216 条辅助流。 |

记住三个不同的数据来源。原图 X 只供发送端选择及事后评测。基础图 P 由双方从基础流 B 解码得到。共享库中每个值 V 都来自独立参考图 R 和它的 q3 重建。H 表示亮度减高斯模糊亮度，V = H(R) − H(Pᵣ)。把 V 乘强度后加到 P 的三个通道，可以补入正负亮度变化。键只帮助找候选，值才直接改变图像。

## 第三步　亲手复解 kodim08 的一个真实块

在完成第一步的同一个终端粘贴以下代码。它只读取已有文件，使用 NumPy 和 SciPy，通常不需要加载网络。最后几行才读原图核算 SSE。想模拟接收端时可以不执行这几行。

~~~powershell
@'
from pathlib import Path
import sys, csv
import numpy as np
sys.path.insert(0, "external_prior")
from texture_retrieval import OUT, bank, rgb, blocks, keys, top, unpack, render, HEADER

folder = OUT / "full"
name, j = "kodim08", 102
p = rgb(OUT / "base" / (name + ".png"))
k, v, tag = bank(folder)
q = keys(p)
table = top(q, k)
raw = (folder / "streams" / (name + "_B4.txp")).read_bytes()
mode, rank, strength = unpack(raw, len(q), tag)
ids = table[np.arange(len(q)), rank]
y = render(p, v, ids, strength)
assert np.array_equal(y, rgb(folder / "decoded" / (name + "_B4.png")))
assert len(raw) == HEADER.size + (len(q) + 4*np.count_nonzero(strength) + 7)//8
print("shape", p.shape, q.shape, k.shape, v.shape)
print("top4", table[j], "rank", rank[j], "id", ids[j], "alpha", strength[j]/4)
print("active", np.count_nonzero(strength), "bytes", len(raw))
print("source", list(csv.DictReader((folder / "bank/entries.csv").open(encoding="utf8")))[ids[j]])
print("bits", f"1{rank[j]:02b}{strength[j]-1:02b}")
# 以下从原图核算误差，接收端解码并不需要原图
x = blocks(rgb("data/kodak/" + name + ".png"))[j].astype(float)
def error(image):
    return ((x - blocks(image)[j])**2).sum()
print("SSE", error(p), error(y), "gain", error(p)-error(y))
'@ | & $py -
~~~

### 怎样解释打印结果

1. 图片是宽 768、高 512 的 RGB 图。数组先写高再写宽，所以是 (512, 768, 3)。每行 24 块，共 16 行。编号从 0 开始，102 = 4 × 24 + 6，所以左上角是 (192,128)。
2. 每块分 4×4 个小单元，每个单元 8 个梯度方向箱，故每块 128 维。查询矩阵为 (384,128)，库键为 (4096,128)，库值为 (4096,32,32)。top 在每块选 4 个候选，返回 (384,4)。
3. 第 102 号块实际候选顺序为 [3672,1446,2609,1178]。原图参与比较后选了第 3 个候选，零起始排名为 2。全局 ID 2609 的参考图是 2aa4494e6e844cfe6b42212568410073.png，参考块左上角为 (96,768)。另一个位置即使发送相同排名，也会在它自己的候选表查找。
4. 实际发送的 5 位是 **1 | 10 | 11**。首位 1 表示启用，10 表示零起始排名 2，11 表示强度码 3，解码后 α=(3+1)/4=1。若首位是 0，立即进入下一块。跳过块中数组内的排名和 ID 仅为占位，不能解释为实际取用了 ID 0。
5. 编码器先在 4 个候选和 4 个非零强度之间选 SSE 最低的修正，保留跳过。B4 的启用开销比跳过多 4 位。λ=64 时必须让 SSE 降低超过 4×64=256。此块从 1,910,215 降至 1,796,763，下降 113,452，超过阈值。
6. 整张图启用 212 块，头部 13 字节，384 个标志位，212×4 个排名与强度位。辅助流为 13 + ceil((384+848)/8) = 167 字节。基础流 11,955 字节，总计 12,122 字节，bpp = 8×12,122÷(768×512) ≈ 0.246623。不要把缓存 PNG 或 npz 也算入码率。

![第 102 号块的局部误差](../experiments/external_prior_v1/full/crops/local_error.png)

这个块同时是全图集整块收益最大和局部损失最大的位置。16 个局部区域有 9 个变差，黄框里 SSE 增加了 18,089。块级目标得到改善，并不要求每个像素都改善。

## 第四步　把指标算回研究结论

~~~powershell
$s = Get-Content "$f/summary.json" -Raw | ConvertFrom-Json
$s.retention
$s.B4.benefits.psnr
$s.vs_interpolated.psnr
Import-Csv "$f/blocks.csv" | Where-Object { $_.image -eq 'kodim08' -and $_.block -eq '102' } | Format-List
Import-Csv "$f/retrieval.csv" | Select-Object -First 3
~~~

| 你要回答的问题 | 应对照什么 | 本轮答案 |
|---|---|---|
| 库内有能改善的值吗 | B2 对 B0 | 全库加跳过，PSNR 平均提高 0.08812 dB。它是当前规则下的上限。 |
| 上下文筛选有用吗 | B3 对 B1 | 两者同为 4 个候选，λ=0。累计 SSE 改善占全库 12.16% 与 7.40%。实际启用数不同。 |
| 收费后还保留多少 | B4 对 B3，另看 B4 对 B1L | B4 保留 B3 的 98.60% 收益。B1L 也使用 λ=64。共同启用数的比较看 retrieval.csv，属于事后估算。 |
| 相同传输预算是否值得 | B4 对 matched.csv | 提升 0.01043 dB，相同字节增加基础流预计提升 0.04086 dB。插值仅在已有码率范围内使用。 |
| 视觉上是否更好 | LPIPS、DISTS 和 crops | B4 相对 B0 分别有 9 张和 8 张改善，不能宣称感知质量稳定提升。 |

收益保留率 = 所有图片的 B3 改善量之和 ÷ 所有图片的 B2 改善量之和 = 9,133,479 ÷ 75,108,805。它和命中率不同。命中指严格改善时，Top-4 中至少有一个修正能达到全库最小 SSE，本轮为 143/9,216。解码一致率则是所选结果能否被接收端准确复现，本轮为 216/216。三项统计不能相互替代。

**看表时留意正负号。** per_image.csv 是原始值，PSNR 越高越好，LPIPS 和 DISTS 越低越好。summary.json 的 benefits 及 matched.csv 统一为正数有利于方案。B2 的 query_ms 包含全库搜索，B3/B4 仅含检索，不能直接当作完整编解码时延。

## 第五步　何时重跑

- 只读懂数据时，上面四步即可。想单步调试，在 VS Code 里把工作目录设为项目根目录，跟踪 j=102 对应的 table、rank、strength 和 ids。可把练习临时粘到 Python 交互窗口中逐行执行。
- 想验证发送与接收隔离时，可运行下文 verify_decoding.py 命令。它会更新复解日志与 replay.csv，原始权重、基础流和正式重建保持不变。
- 从零复现请用已有数据和权重的独立副本，保留基线，目标 experiments/external_prior_v1 应尚未创建。先跑 smoke，确认 18 条辅助流验证通过，再跑 full。不要删除本机已完成的目录。
- 修改特征、阈值或库时要为新实验设置独立目录。代码目前固定第一轮格式，config.json 记录了参数，其中有些由程序常量实现，仅改 JSON 不会自动改变键维度、权重、分块或码流协议。改变规则请同步两端、更新版本、重建配对缓存并单独评测。

## 环境和输入

在 project1 根目录用 PowerShell 7 运行。需要 Windows x64、支持 AVX2 的 CPU、MinGW GCC、Arial、项目主环境及 MS-ILLM 独立环境。此次主环境 Python 3.12.10、torch 2.15 CPU、NumPy 1.26.4、SciPy 1.17.1，独立环境 Python 3.10.11、torch 2.0.1 CPU、neuralcompression 0.3.0、compressai 1.2.8。具体依赖见每次运行的 audit.json。请只解码可信本地 MSI1 文件，其中含 pickle。

需要 data/kodak、data/clic2020/test、.cache/torch/hub/checkpoints 的 q3 权重、项目已有的 experiments/msillm_kodak/quality_3 至 quality_6 码流和 q3 重建，以及 results/msillm_kodak_q3 至 q6 的 per_image.csv。LPIPS AlexNet 和 DISTS VGG16 复用主环境权重缓存。prepare_dataset.py 在目标目录存在时主动停止。复现请使用新项目副本，避免覆盖首轮结果。请勿对不同配置复用已有缓存。

## 从零运行

以下为执行顺序。任一命令失败应停下检查，修正后从失败步骤续跑。首轮结果保留在 experiments/external_prior_v1，旧指标缺少输入指纹，不能直接续评。以下命令写入 texture_trial_02，结束后运行 `Remove-Item Env:PRIOR_RUN_NAME` 切回首轮。执行时用 Tee-Object 保存标准输出与错误。小库和正式库分别为 smoke 与 full。按图写入的参考图和指标可以在同一冻结配置下续跑。

~~~powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS=2
$d='external_prior'
$env:PRIOR_RUN_NAME='texture_trial_02'
$o="experiments/$env:PRIOR_RUN_NAME"
$py='.venv/Scripts/python.exe'
$ms='.venv-msillm/Scripts/python.exe'
& $py "$d/prepare_dataset.py"
gcc -shared -O3 -mavx2 -static "$d/exhaustive_search.c" -o "$o/oracle.dll"
& $ms -u "$d/generate_previews.py" decode2
& $ms -u "$d/generate_previews.py" refs2
& $py -u "$d/run_experiment.py" smoke
& $py -u "$d/evaluate_metrics.py" smoke
& $py "$d/analyze_results.py" smoke
& $py "$d/verify_results.py" smoke
& $py "$d/compare_rates.py" smoke
& $py "$d/analyze_retrieval.py" smoke
& $ms -u "$d/generate_previews.py" refs
& $ms -u "$d/generate_previews.py" decode
& $py -u "$d/run_experiment.py" full
& $py -u "$d/evaluate_metrics.py" full
& $py "$d/analyze_results.py" full
& $py "$d/verify_results.py" full
& $py "$d/compare_rates.py" full
& $py "$d/analyze_retrieval.py" full
& $py "$d/visualize_block_errors.py"
& $py "$d/verify_decoding.py"
~~~

最后两步分别生成整块与局部误差图、在无原图及发送端日志的新临时目录中重新解码。后者要额外临时复制 q3 权重。replay.csv 记录全部辅助重建 RGB 的 SHA-256。人工撰写的结果解读在 experiments/external_prior_v1/full/report.md，重新运行不会改写这份解读。

已跑完小库、保留配置及 oracle.dll，且上一次进程已退出时，可在项目根目录执行 `.venv/Scripts/python.exe -u external_prior/resume_experiment.py`。脚本先检查已保存的图像和码流长度，备份仅写出码流的中断文件，然后依次完成尚缺的参考图、基础解码、正式编解码及评测。进度追加写入 resume.log。它按已冻结的一轮运行设计，不适用于换库后沿用旧结果。

analyze_retrieval.py 做事后诊断。只在 B2 严格改善时，用 B3 与 B2 的块级整数收益相等判断命中，覆盖多个并列最优 ID。retrieval.csv 对每张图取 B4 启用块数与四张候选表可改善块数的最小值，在相同启用块数上比较最佳累计收益。budget_estimate.csv 枚举每图每种可行启用数，按块增益从大到小累加并计算实际协议长度，best_budget_estimate.csv 记录相对插值基线最有利的一点。额外曲线为事后推算，不视作已传输的码流，不用于选 λ。

独立复解可在新副本中仅放 q3 权重、公共配置、q3 基础流、full/bank 两个 npy 和 full/streams。先运行 generate_previews.py decode 生成接收端基础 PNG，再用主环境运行 texture_retrieval.py full。后者输出逐条摘要，可与原 decoder.log 的前四列比较。PNG 是基础流的无损中间缓存，不计入传输。通信内容为两个单独的文件，没有额外容器。文件配对与基础模型版本预先约定。接收端不读取原图、manifest、编码器摘要或 npz。运行时使用本地同版本软件，跨平台一致性尚未测试。

## 固定规则

- CLIC 全图按相对路径排序。文件与 RGB 哈希、32×32 亮度 DCT 左上 8×8 去 DC 后的 63 位感知哈希记在 manifest.csv。排除与 Kodak 汉明距离 ≤8 或像素相同的图，再按像素去重。此筛查不能保证排除重裁剪或旋转。Python Random(42) 一次抽取 72 张。编号 0–63 建库，64–71 验证，不作为测试。前两张建小库，冒烟流程仅调试，不用于选参。
- 对齐 q3 重建。RGB 亮度权重 0.299、0.587、0.114。整图高斯 σ=1.2、半径 5，Sobel 与高斯均为 mirror。高频差为原图高频减预览高频。右下边界 reflect 补齐，验证只累加有效像素。只从完整、非零键的块按每图 64 块无放回采样，NumPy default_rng(42)。库键值都是 float32，按图及抽取次序编号。
- 整图 Sobel 后切 32×32 块。每块 4×4 个单元，各有 8 个无向方向箱，按幅值硬分箱，128 维整体 L2 归一化。零查询向量全同分。双精度点积保留 10 位小数，稳定排序，同分按 ID。随机对照按每图重置的种子 17、43、91 和扫描序号无放回抽 4 个。
- 以 floor(P+αV+0.5) 四舍五入到整数后截断至 0–255。P 是整数，因此可提前对 αV 取整。全库搜索逐项计算裁剪后的三通道 SSE，单块上界 199756800，int32 可容纳。C 端逐 ID、逐强度、严格改善才替换。跳过优先，随后较小排名、较小强度。全库同分取较小 ID。verify_results.py 按固定位置为每图独立复算一个块，另有三块合成输入测试。
- B0 直接解码。B1 是三个随机种子的均值，逐种子组名如 B1s17。B1L 使用相同的计费 λ。B2 为全库理想选择并实际发送 12 位 ID。B3 是 Top-4 且 λ=0。B4 在 Top-4 最优块改善严格大于 4λ 时启用。先在验证集汇总所有辅助流字节，选辅助码率 ≤0.002 bpp 时总 ΔSSE 最大的 λ，同分取小者，无可行点取最低码率。预算约合 Kodak 每图 98 字节，用于限制额外开销，只约束验证集整体。冒烟 λ=512 单独固定。正式验证前将原拟固定每 bit 512 SSE 的自我重复目标改为上述约束，未使用 Kodak 正式结果调参。
- TXP1 头 13 字节。4 字节 ASCII、8 字节键值原始字节串 SHA-256 前缀、1 字节模式（0 为 Top-4，255 为全库，其他为随机种子）。按行扫描，每块 1 位标志，启用再写 2 位排名或 12 位 ID 及 2 位强度（编码 0 至 3 对应 1/4 至 1），高位在前，末尾补零。库标识只做版本检查。全跳过也传头和标志。协议假定双端已部署相同的冻结库。
- per_image.csv 的 query_ms 对 B3/B4 是键提取和检索，对 B1 是候选生成，对 B2 是全枚举，计时范围不同。decoder_query_ms 不含基础网络。重复调用、CPU 负载与磁盘均可影响耗时。比较时优先参考质量与字节。
- summary.json 中收益统一正值为好。PSNR 用方案减对照，LPIPS、DISTS 用对照减方案。配对 bootstrap 以图为单位，种子 42 重采样 10000 次。B1 先对每图三个种子求平均。matched.csv 是逐图线性 bpp 插值；sensitivity.csv 额外比较对数码率插值。两者均不外推。q3 用本轮重测值锚定，q4–6 读取基线表并复核码流字节。等效字节按 q3–q4 斜率反推，属于估计。
- blocks.csv 中每块按原图梯度 RMS<3、去低频后峰值能量占比>0.09、结构张量一致性>0.65 依序划入平滑、周期、边缘，其余为非规则纹理。它们是诊断代理，不参与编解码。seam_change 为块上边和左边相邻像素差相对原图的平方误差变化，正数变差。worse_tiles 统计块内 16 个 8×8 区域中 SSE 变差数。失败图黄框标出局部最差 8×8。typical 取该类已启用块中位收益附近的样例。可视图采用同坐标 96×96 放大，两行误差图分别显示绝对误差 ×5 和相对 B0 的带符号修正 ×12 加 128。mask 的灰度 0/63/126/189/252 对应跳过至最大强度。

## 产物

独立目录中 config.json、manifest.csv 和日志供复核。references 保存配对基础流和重建，base 是接收端解码缓存。各子目录 bank/entries.csv 记录 ID 来源。每图 npz 保存候选及决策追踪，组内列为 ID、排名或全库编号、强度码、SSE 改善，跳过时后两项为零。encoder.csv 和 decoder.log 用于核对，streams、decoded、crops、blocks.csv、textures.csv、per_image.csv、summary.json、audit.json、rd.png、paired.png 分别保留实测和可视结果。大型产物沿用项目忽略规则保存在本地，无自动上传。
