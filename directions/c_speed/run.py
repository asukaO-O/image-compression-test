"""C: run the upstream CoD-Lite, DiT-IC or AEIC codecs."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.paper_job import dataset_path, run_job

LITE_RATES = {1: "0039", 2: "0312", 3: "1250"}


def run_lite(args, source, out):
    repo = args.repo.resolve() / "CoD_Lite"
    for point in args.points:
        base = repo / "pretrained/CoD_Lite" / f"CoD_Lite_bpp_0_{LITE_RATES[point]}"
        checkpoint, config = base.with_suffix(".pt"), base.with_suffix(".yaml")
        target = out / str(point)
        streams = target / "bitstreams"
        for action, src, dst in [("compress", source, streams),
                                 ("decompress", streams, target / "reconstructions")]:
            command = [args.python, "-m", "finetuned_one_step_codec.inference", action,
                       "--ckpt", str(checkpoint), "--config", str(config),
                       "--input", str(src), "--output", str(dst)]
            run_job(repo, command, target / f"{action}.log", dry_run=args.dry_run,
                    required=(checkpoint, config, src), destinations=(dst,))


def run_checkpoint(args, source, out):
    repo = args.repo.resolve()
    target = out / str(args.quality)
    images, streams = target / "reconstructions", target / "bitstreams"
    checkpoint = args.checkpoint.resolve()
    required = [source, checkpoint]
    if args.method == "dit_ic":
        config = "configs/inference_merge.yaml"
        command = [args.python, "-u", "compress.py", "--config_path", config, "--use_merge"]
        required.extend([repo / "compress.py", repo / config])
    else:
        sd, decoder = args.sd.resolve(), args.decoder.resolve()
        command = [args.python, "src/compress.py", "--codec_type", args.method.upper().replace("_", "-"),
                   "--sd_path", str(sd), "--vae_decoder_path", str(decoder), "--use_practical_entropy_coding"]
        required.extend([repo / "src/compress.py", sd, decoder])
    command.extend(["--codec_path", str(checkpoint), "--img_path", str(source),
                    "--rec_path", str(images), "--bin_path", str(streams)])
    run_job(repo, command, target / "run.log", dry_run=args.dry_run,
            required=required, destinations=(images, streams))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo", type=Path, required=True, help="Upstream Git checkout")
    common.add_argument("--python", default=sys.executable, help="Absolute path to upstream Python")
    common.add_argument("--dataset", choices=["kodak", "clic2020_test"], default="kodak")
    common.add_argument("--output", type=Path)
    common.add_argument("--dry-run", action="store_true")
    models = parser.add_subparsers(dest="method", required=True)
    lite = models.add_parser("cod_lite", parents=[common])
    lite.add_argument("--points", type=int, nargs="+", choices=LITE_RATES, default=list(LITE_RATES))
    for name in ("dit_ic", "aeic_se", "aeic_me"):
        model = models.add_parser(name, parents=[common])
        model.add_argument("--checkpoint", type=Path, required=True)
        model.add_argument("--quality", type=int, default=1, help="Output label for this checkpoint")
        if name.startswith("aeic"):
            model.add_argument("--sd", type=Path, required=True)
            model.add_argument("--decoder", type=Path, required=True)
    args = parser.parse_args()
    source = dataset_path(args.dataset)
    out = args.output.resolve() if args.output else ROOT / "experiments/papers" / args.dataset / args.method
    if args.method == "cod_lite":
        if len(set(args.points)) != len(args.points):
            parser.error("Duplicate point")
        run_lite(args, source, out)
    else:
        run_checkpoint(args, source, out)


if __name__ == "__main__":
    main()
