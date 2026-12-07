# Week 1 验收清单

更新日期：2026-12-07
代码提交：以 `git log -1` 为准（Week 1 evaluation pipeline、CLIC 数据与外部接入）

本文件区分“代码仓库已经完成并验证”的内容，以及“仍需全组共同完成”的内容。不要把计划当成已实现成果。

## A. 代码仓库部分（已完成并本地验证）

- [x] 统一目录结构：`models/`、`evaluation/`、`configs/`、`scripts/`、`docs/`、`tests/`
- [x] Python 3.12.10 项目虚拟环境与固定版本 `requirements.txt`
- [x] `scripts/check_environment.py` 能检查 PyTorch、CompressAI、LPIPS、DISTS、FID、BPG
- [x] Kodak 24 张图下载、PNG 校验、宽高/字节数/SHA256 manifest
- [x] PSNR 实现：RGB uint8、`data_range=255`、逐图计算
- [x] LPIPS 实现：`lpips==0.1.4`、AlexNet、输入 `[-1,1]`
- [x] DISTS 实现：`DISTS-pytorch==0.1`、VGG16、输入 `[0,1]`
- [x] FID 实现：`pytorch-fid==0.3.0`、InceptionV3 pool3、集合级
- [x] bpp 实现：真实码流文件字节数 / 原图像素数
- [x] BPG 0.9.8 适配器：`bpgenc`/`bpgdec`、4 个质量点、真实 `.bpg` 码流
- [x] CompressAI `bmshj2018-hyperprior` 基线：4 个质量点、GIC1 自描述容器
- [x] 统一命令：`run_compression.py` / `evaluate.py` / `plot_rd_curve.py`
- [x] 外部论文输出入口：`evaluate_external.py`
- [x] 一键复现：`scripts/reproduce_week1.py`
- [x] 交叉验收辅助：`scripts/compare_metrics.py`
- [x] 单元测试：PSNR 已知值、bpp 公式、GIC1 容器往返/截断、PNG 读写
- [x] 协议文档：`docs/metric_protocol.md`、`docs/dataset_protocol.md`
- [x] 实验记录模板：`docs/experiment_log.md`

## B. 本机数据与实验

- [x] Kodak：24 张图，位于 `data/kodak/`
- [x] CLIC2020 test：428 张图，1.62 GB；178 mobile + 250 professional，`scripts/check_dataset.py` 完整性校验通过
  - 官方压缩包 SHA256 与实际数量记录在 `configs/dataset_manifest.json`
  - 数据本身不提交 Git；换机器后重新运行 `python scripts/prepare_dataset.py --dataset clic2020 --download-clic` 即可
- [x] BPG 参考 RD：4 个质量点 × 24 张图
- [x] CompressAI 学习型基线：4 个质量点 × 24 张图
- [x] `results/metrics.csv`、`results/metrics.json`、逐图 CSV、RD 曲线
- [ ] 四人交叉验收：需要每位成员用同一 commit、同一命令各跑一次，并比较逐图数字

## C. 仍需小组/个人完成（不属于代码仓库自动生成）

- [ ] 四篇核心论文的阅读笔记与数据流图：
  - Scale Hyperprior
  - Rate-Distortion-Perception Tradeoff
  - HiFiC / MS-ILLM
  - 扩散压缩综述（泛读）
- [ ] 四人分别运行 `python scripts/reproduce_week1.py`，用 `compare_metrics.py` 检查一致性
- [ ] 确认 A/B/C/D 方向分工与下一周计划
- [ ] 在 `docs/experiment_log.md` 中补全负责人、Git commit 和最终数字

## D. 统一验收命令

```powershell
# 环境
python scripts/check_environment.py

# 数据
python scripts/prepare_dataset.py --dataset kodak
python scripts/check_dataset.py

# 一条命令跑完 Kodak（BPG + CompressAI + 指标 + RD 曲线）
python scripts/reproduce_week1.py

# 单元测试
python -m unittest discover -s tests -v
```

## E. 一致性判定

同一 commit、同一配置、同一设备与软件版本下：

| 指标 | 期望 |
|---|---|
| bpp | 逐图完全一致（文件字节数确定） |
| PSNR | 逐图完全一致（uint8 确定性计算） |
| LPIPS | 逐图在 `rtol=1e-4, atol=1e-6` 内一致 |
| DISTS | 逐图在 `rtol=1e-4, atol=1e-6` 内一致 |
| FID | 集合级数字一致或在极小误差内 |

比较命令：

```powershell
python scripts/compare_metrics.py `
  --a results/bpg_kodak_q22/per_image.csv `
  --b D:\path\to\another_member\per_image.csv
```

若不一致，先核对：

1. Git commit 是否相同；
2. 质量点、模型权重、BPG 参数是否相同；
3. 是否有人改变了 resize/crop/颜色空间；
4. 是否把容器头、JSON 元数据或某条 latent 流漏出 bpp。
