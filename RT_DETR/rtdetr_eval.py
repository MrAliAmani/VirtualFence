"""RT-DETR evaluation via PaddleDetection command-line wrapper.

This helper launches `paddledet.tools.eval` with the desired configuration
and collects the JSON metrics for later comparison.

Example:
    python rtdetr_eval.py \
        --config d:/Projects/VirtualFence/specs/rtdetr/rtdetr_r50vd_6x_crowdhuman.yml \
        --weights d:/models/rtdetr_r50vd_6x_crowdhuman.pdparams \
        --output d:/Projects/VirtualFence/results/rtdetr/metrics.json

Prerequisites:
    pip install paddlepaddle paddlepaddle-gpu paddledet
    # verify `python -m paddledet.tools.eval -h`
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RT-DETR via PaddleDetection")
    parser.add_argument("--config", type=Path, required=True, help="PaddleDetection config file")
    parser.add_argument("--weights", type=Path, required=True, help="Model checkpoint .pdparams")
    parser.add_argument("--output", type=Path, required=True, help="Path to save metrics JSON")
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable to launch paddledet.tools.eval (default: current interpreter)",
    )
    parser.add_argument(
        "--overrides",
        nargs="*",
        default=[],
        help="Additional key=value overrides passed to PaddleDetection eval (e.g. EvalReader.dataset.dataset_dir=PATH)",
    )
    parser.add_argument("--device", default="gpu", choices={"gpu", "cpu"}, help="Device flag to inject (place)")
    return parser.parse_args()


def build_command(args: argparse.Namespace, metrics_path: Path) -> List[str]:
    cmd = [args.python, "-m", "paddledet.tools.eval", "-c", str(args.config)]
    override_tokens = list(args.overrides)
    override_tokens.append(f"weights={args.weights}")
    override_tokens.append(f"use_gpu={'True' if args.device == 'gpu' else 'False'}")
    override_tokens.append(f"output_eval={metrics_path}")
    cmd.extend(["-o", ",".join(override_tokens)])
    return cmd


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        metrics_path = Path(tmpdir) / "eval_metrics.json"
        cmd = build_command(args, metrics_path)
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)

        if not metrics_path.exists():
            raise FileNotFoundError(f"Expected metrics file not produced: {metrics_path}")

        metrics = json.loads(metrics_path.read_text())
        payload = {
            "config": str(args.config),
            "weights": str(args.weights),
            "device": args.device,
            "overrides": args.overrides,
            "metrics": metrics,
        }
        args.output.write_text(json.dumps(payload, indent=2))
        print(f"Saved RT-DETR metrics to {args.output}")


if __name__ == "__main__":
    main()
