# 接入外部论文代码与模型

这份约定用于把从论文仓库拉下来的算法代码接入本仓库的统一评测，同时不破坏 Week 1 已经固定的评测环境。

如果你已经有 `reconstructions/` 和 `bitstreams/` 两个目录，最快的方式是直接运行：

```powershell
python scripts/evaluate_external.py `
  --name mycodec_kodak_q1 `
  --dataset kodak `
  --reconstructions D:\paper\recon `
  --bitstreams D:\paper\bitstreams `
  --codec mycodec --quality 1
```

不需要手工写 metadata。下面的方案适合希望长期集成、或需要标准 experiment 目录的情况。

## 1. 最重要的原则：算法环境与评测环境分离

- 本仓库的 `.venv` 是**评测参考环境**：Python 3.12、CPU PyTorch 2.15.0、CompressAI 1.2.8、NumPy 1.26.4。
- 论文代码可能需要不同的 PyTorch、CUDA、NumPy 或 `timm`/`transformers` 版本。**不要直接把这些依赖装进本仓库的 `.venv`**，否则可能破坏 PSNR/LPIPS/DISTS/FID 的可复现性。
- 推荐做法：
  1. 为每个论文代码单独创建虚拟环境（或 conda 环境）；
  2. 在算法环境里运行编码/解码，输出标准目录；
  3. 回到本仓库的 `.venv`，只读取码流和重建图计算指标。

## 2. 方案 A：在 `models/` 下写适配器（依赖兼容时推荐）

如果论文代码的依赖与本仓库兼容，可以实现 `models/base.py` 的 `BaseCodec`：

```python
from models.base import BaseCodec, CompressedImage

class MyCodec(BaseCodec):
    name = "my_codec"

    def compress(self, image_path):
        # 1) 读取 image_path
        # 2) 用论文模型编码，得到真实码流字节
        # 3) 解码得到 HxWx3 uint8 RGB 重建图
        return CompressedImage(
            bitstream=bitstream_bytes,
            reconstruction=reconstruction_uint8,
            metadata={
                "codec": self.name,
                "codec_version": "...",
                "quality": self.quality,
                "model_weights_sha256": "...",
                # 记录任何解码必需的辅助信息
            },
        )
```

然后在 `models/__init__.py` 的 `create_codec` 中注册，并在 `configs/experiments/` 增加配置，即可用：

```powershell
python scripts/run_compression.py --config configs/experiments/my_codec.yaml
python scripts/evaluate.py --experiment experiments/my_codec/quality_1 --dataset data/kodak
```

注意：`bitstream` 必须是**解码器实际需要的完整字节**。如果模型需要多个文件（例如超先验、side information），请自己定义一个容器，把所有必需字节写进一个 `.bin`，并把容器头计入 bpp。

## 3. 方案 B：外部环境运行，输出标准目录（推荐用于依赖冲突）

论文代码在自己的环境里跑完后，把产物整理成：

```text
experiments/
└── my_codec_kodak/
    └── quality_1/
        ├── bitstreams/
        │   └── kodim01.bin
        ├── reconstructions/
        │   └── kodim01.png
        └── metadata/
            └── kodim01.json
```

约定：

- 文件名 stem 必须与数据集原图一致（Kodak 为 `kodim01` … `kodim24`）。
- 重建图必须是 RGB、8-bit PNG，尺寸与原图完全一致；不要 resize/crop。
- 每个 `metadata/<stem>.json` 至少包含：

```json
{
  "experiment": "my_codec_kodak",
  "run_name": "my_codec_kodak_q1",
  "dataset": "kodak",
  "codec": "my_codec",
  "codec_version": "commit-or-version",
  "quality": 1,
  "image": "kodim01.png",
  "width": 768,
  "height": 512,
  "bitstream_file": "experiments/my_codec_kodak/quality_1/bitstreams/kodim01.bin",
  "bitstream_bytes": 123456,
  "bpp": 2.51,
  "protocol_version": "2026-12-05.1",
  "model_weights_sha256": "..."
}
```

其中：

- `bpp` 必须按真实码流文件大小计算：`8 × bitstream_bytes / (width × height)`。
- 如果模型有多个码流文件，请全部计入 `bitstream_bytes`，或打包成一个自描述容器。
- 不要用熵模型估计的 bpp 替代真实文件大小。

然后执行：

```powershell
python scripts/evaluate.py `
  --experiment experiments/my_codec_kodak/quality_1 `
  --dataset data/kodak
```

## 4. 如果论文代码只输出重建图

只输出 PNG 重建图时：

- `evaluation/psnr.py`、`lpips.py`、`dists.py`、`fid.py` 的函数可以直接使用；
- 但 `scripts/evaluate.py` 的标准实验入口需要 `bitstreams/` 和 `metadata/`，因此不能直接得到完整的 bpp + 指标汇总；
- 需要回到模型代码中调用它的熵编码器，导出真实码流，或者明确标注“只评估重建质量，bpp 未测”。

统一评测平台不会接受用熵估计替代真实 bpp 的结果。

## 5. 模型权重与环境记录

每个实验至少记录：

- 论文/仓库 URL 与 commit；
- 模型权重来源与 SHA256；
- PyTorch、CUDA、Python 版本；
- 质量参数/码率点；
- 码流容器是否包含所有解码必需信息；
- 是否使用 GPU，以及 GPU 型号。

这些信息应写入 `metadata/<stem>.json` 或 `experiments/<name>/.../experiment.json`，方便四人交叉验收。

## 6. 建议的接入顺序

1. 先跑通 Kodak 24 张图，确认重建图尺寸、颜色空间和文件名；
2. 再导出真实码流，确认 bpp 口径；
3. 用 `scripts/evaluate.py` 计算 PSNR；
4. 加入 LPIPS/DISTS/FID；
5. 最后再扩到 CLIC2020 test 的 428 张图。
