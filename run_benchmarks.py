"""Run lm-evaluation-harness on the base model and/or LoRA adapters.

Each model is evaluated by a separate `lm_eval` process so that two models can run
in parallel on two GPUs. No chat template is applied: the base model and all
adapters were trained on the plain Bactrian prompt format, so anything else would
make them incomparable.

Examples:
    # base model only, quick smoke check
    python run_benchmarks.py --models base=base --tasks belebele_eng_Latn --limit 20

    # all five models, one process per model (run two in parallel from the notebook)
    python run_benchmarks.py --models base=base,r8-s42=/path/to/checkpoint-700 \\
        --output-dir /kaggle/working/results/bench
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger("run_benchmarks")

DEFAULT_BASE = "Qwen/Qwen2.5-1.5B"
DEFAULT_TASKS = "belebele_eng_Latn,belebele_rus_Cyrl,xnli_en,xnli_ru,arc_easy,hellaswag"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True,
                   help="Comma separated name=path pairs; path is 'base' or an adapter dir.")
    p.add_argument("--base-model", default=DEFAULT_BASE)
    p.add_argument("--tasks", default=DEFAULT_TASKS)
    p.add_argument("--output-dir", default="results/bench")
    p.add_argument("--batch-size", default="8")
    p.add_argument("--num-fewshot", type=int, default=None,
                   help="Override the per-task default (default: harness value, e.g. 0 for arc_easy).")
    p.add_argument("--limit", type=float, default=None,
                   help="Evaluate only the first N examples per task (smoke testing).")
    p.add_argument("--device", default="cuda", help="e.g. cuda:0 when using CUDA_VISIBLE_DEVICES.")
    p.add_argument("--dtype", default="float16",
                   help="float16: T4 has no bf16 support and Qwen2.5 configs say bfloat16.")
    p.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    return p.parse_args()


def parse_models(spec):
    models = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise SystemExit(f"Bad --models entry {item!r}; expected name=path")
        name, path = item.split("=", 1)
        models.append((name.strip(), path.strip()))
    if not models:
        raise SystemExit("--models is empty")
    return models


def check_adapter(path):
    p = Path(path)
    cfg = p / "adapter_config.json"
    weights = p / "adapter_model.safetensors"
    if not cfg.exists() or not weights.exists():
        raise SystemExit(f"{path}: adapter_config.json / adapter_model.safetensors missing")
    size_mib = weights.stat().st_size / 2**20
    if size_mib < 1.0:
        raise SystemExit(f"{path}: adapter weights are only {size_mib:.2f} MiB (empty adapter)")
    return json.load(open(cfg)), size_mib


def build_command(args, name, path, out_path):
    model_args = [f"pretrained={args.base_model}", f"dtype={args.dtype}"]
    if path != "base":
        model_args.append(f"peft={path}")
    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", ",".join(model_args),
        "--tasks", args.tasks,
        "--batch_size", str(args.batch_size),
        "--device", args.device,
        "--output_path", str(out_path),
    ]
    if args.num_fewshot is not None:
        cmd += ["--num_fewshot", str(args.num_fewshot)]
    if args.limit is not None:
        limit = int(args.limit) if float(args.limit).is_integer() else args.limit
        cmd += ["--limit", str(limit)]
    return cmd


def run_stream(cmd):
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"lm_eval failed with exit code {proc.returncode}")


def resolve_output(out_path):
    """Return the file lm_eval actually wrote.

    lm-eval 0.4.x treats an --output_path ending in .json as a name template and
    writes `<stem>_<timestamp>.json` next to it, so the requested path itself never
    appears.
    """
    if out_path.exists():
        return out_path
    matches = sorted(out_path.parent.glob(f"{out_path.stem}_*.json"),
                     key=lambda p: p.stat().st_mtime)
    return matches[-1] if matches else None


def report(out_path):
    data = json.load(open(out_path))
    results = data.get("results", {})
    for task, metrics in results.items():
        for key, value in metrics.items():
            if key.endswith("stderr,none"):
                continue
            if isinstance(value, float):
                print(f"  {task}: {key} = {value:.4f}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    try:
        import lm_eval  # noqa: F401
        import importlib.metadata as md
        logger.info("lm-eval version: %s", md.version("lm-eval"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("lm_eval is not importable (%s); pip install -U lm-eval", exc)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, path in parse_models(args.models):
        if path == "base":
            logger.info("model %s: base %s", name, args.base_model)
        else:
            cfg, size_mib = check_adapter(path)
            logger.info("model %s: adapter %s (r=%s, alpha=%s, %.1f MiB)",
                        name, path, cfg["r"], cfg["lora_alpha"], size_mib)

        out_path = out_dir / f"{name}.json"
        cmd = build_command(args, name, path, out_path)
        if args.dry_run:
            print("$", " ".join(cmd))
            continue
        run_stream(cmd)
        written = resolve_output(out_path)
        if written is None:
            raise RuntimeError(f"lm_eval did not write results for {out_path.name}")
        if written != out_path:
            written.replace(out_path)
        report(out_path)


if __name__ == "__main__":
    main()
