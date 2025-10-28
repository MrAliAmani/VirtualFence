"""Compare YOLO vs RT-DETR performance metrics.

Loads metrics from evaluation results and generates comparison visualizations.

Usage:
    python compare_models.py \
        --yolo-metrics YOLO/reports/yolov8n/metrics.json \
        --rtdetr-metrics RT_DETR/reports/rtdetrv2s/metrics.json \
        --output results/comparison
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare YOLO and RT-DETR metrics")
    parser.add_argument("--yolo-metrics", type=Path, required=True, help="YOLO metrics.json")
    parser.add_argument("--rtdetr-metrics", type=Path, required=True, help="RT-DETR metrics.json")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    return parser.parse_args()


def load_metrics(metrics_path: Path) -> Dict[str, Any]:
    """Load metrics from JSON file."""
    with metrics_path.open() as f:
        return json.load(f)


def plot_map_comparison(yolo_metrics: Dict, rtdetr_metrics: Dict, output_dir: Path) -> None:
    """Plot mAP comparison bar chart."""
    metrics_names = ["mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall", "F1"]
    yolo_values = [
        yolo_metrics["map50"],
        yolo_metrics["map50_95"],
        yolo_metrics["precision"],
        yolo_metrics["recall"],
        yolo_metrics["f1"],
    ]
    rtdetr_values = [
        rtdetr_metrics["map50"],
        rtdetr_metrics["map50_95"],
        rtdetr_metrics["precision"],
        rtdetr_metrics["recall"],
        rtdetr_metrics["f1"],
    ]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width/2, yolo_values, width, label="YOLO", color="#FF6B6B")
    ax.bar(x + width/2, rtdetr_values, width, label="RT-DETR", color="#4ECDC4")
    
    ax.set_xlabel("Metrics", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("YOLO vs RT-DETR: Detection Metrics Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Metrics comparison saved: {output_dir / 'metrics_comparison.png'}")


def plot_speed_comparison(yolo_metrics: Dict, rtdetr_metrics: Dict, output_dir: Path) -> None:
    """Plot FPS and latency comparison."""
    models = ["YOLO", "RT-DETR"]
    fps_values = [yolo_metrics["fps"], rtdetr_metrics["fps"]]
    
    # Calculate total latency
    yolo_latency = sum(yolo_metrics["speed_ms"].values())
    rtdetr_latency = sum(rtdetr_metrics["speed_ms"].values())
    latency_values = [yolo_latency, rtdetr_latency]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # FPS comparison
    colors = ["#FF6B6B", "#4ECDC4"]
    ax1.bar(models, fps_values, color=colors, alpha=0.8)
    ax1.set_ylabel("Frames Per Second (FPS)", fontsize=12)
    ax1.set_title("FPS Comparison", fontsize=14, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(fps_values):
        ax1.text(i, v + 2, f"{v:.1f}", ha="center", fontsize=11, fontweight="bold")
    
    # Latency comparison
    ax2.bar(models, latency_values, color=colors, alpha=0.8)
    ax2.set_ylabel("Latency (ms)", fontsize=12)
    ax2.set_title("Inference Latency Comparison", fontsize=14, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(latency_values):
        ax2.text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=11, fontweight="bold")
    
    plt.tight_layout()
    plt.savefig(output_dir / "speed_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Speed comparison saved: {output_dir / 'speed_comparison.png'}")


def plot_latency_breakdown(yolo_metrics: Dict, rtdetr_metrics: Dict, output_dir: Path) -> None:
    """Plot latency breakdown by stage."""
    stages = ["Preprocess", "Inference", "Postprocess"]
    yolo_times = [
        yolo_metrics["speed_ms"]["preprocess_ms"],
        yolo_metrics["speed_ms"]["inference_ms"],
        yolo_metrics["speed_ms"]["postprocess_ms"],
    ]
    rtdetr_times = [
        rtdetr_metrics["speed_ms"]["preprocess_ms"],
        rtdetr_metrics["speed_ms"]["inference_ms"],
        rtdetr_metrics["speed_ms"]["postprocess_ms"],
    ]
    
    x = np.arange(len(stages))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, yolo_times, width, label="YOLO", color="#FF6B6B")
    ax.bar(x + width/2, rtdetr_times, width, label="RT-DETR", color="#4ECDC4")
    
    ax.set_xlabel("Pipeline Stage", fontsize=12)
    ax.set_ylabel("Time (ms)", fontsize=12)
    ax.set_title("Inference Latency Breakdown", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "latency_breakdown.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Latency breakdown saved: {output_dir / 'latency_breakdown.png'}")


def generate_comparison_table(yolo_metrics: Dict, rtdetr_metrics: Dict, output_dir: Path) -> None:
    """Generate markdown comparison table."""
    markdown = "# YOLO vs RT-DETR Comparison\n\n"
    markdown += "## Detection Metrics\n\n"
    markdown += "| Metric          | YOLO      | RT-DETR   | Winner    |\n"
    markdown += "|-----------------|-----------|-----------|-----------|:\n"
    
    metrics = [
        ("mAP@0.5", "map50"),
        ("mAP@0.5:0.95", "map50_95"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-Score", "f1"),
    ]
    
    for label, key in metrics:
        yolo_val = yolo_metrics[key]
        rtdetr_val = rtdetr_metrics[key]
        winner = "YOLO" if yolo_val > rtdetr_val else "RT-DETR" if rtdetr_val > yolo_val else "Tie"
        markdown += f"| {label:15} | {yolo_val:.4f}    | {rtdetr_val:.4f}    | {winner:9} |\n"
    
    markdown += "\n## Speed Metrics\n\n"
    markdown += "| Metric          | YOLO      | RT-DETR   | Winner    |\n"
    markdown += "|-----------------|-----------|-----------|-----------|:\n"
    
    yolo_fps = yolo_metrics["fps"]
    rtdetr_fps = rtdetr_metrics["fps"]
    yolo_latency = sum(yolo_metrics["speed_ms"].values())
    rtdetr_latency = sum(rtdetr_metrics["speed_ms"].values())
    
    markdown += f"| FPS             | {yolo_fps:.2f}      | {rtdetr_fps:.2f}      | {'YOLO' if yolo_fps > rtdetr_fps else 'RT-DETR':9} |\n"
    markdown += f"| Latency (ms)    | {yolo_latency:.2f}     | {rtdetr_latency:.2f}     | {'YOLO' if yolo_latency < rtdetr_latency else 'RT-DETR':9} |\n"
    
    markdown += "\n## Summary\n\n"
    
    # Count wins
    yolo_wins = sum(1 for _, key in metrics if yolo_metrics[key] > rtdetr_metrics[key])
    rtdetr_wins = sum(1 for _, key in metrics if rtdetr_metrics[key] > yolo_metrics[key])
    
    if yolo_wins > rtdetr_wins:
        markdown += f"**YOLO** wins overall with {yolo_wins} out of {len(metrics)} detection metrics.\n"
    elif rtdetr_wins > yolo_wins:
        markdown += f"**RT-DETR** wins overall with {rtdetr_wins} out of {len(metrics)} detection metrics.\n"
    else:
        markdown += "**Tie** - Both models perform equally well on detection metrics.\n"
    
    markdown += f"\n**Speed**: YOLO is {yolo_fps / rtdetr_fps:.2f}x faster in FPS.\n"
    
    markdown += "\n## Recommendations\n\n"
    markdown += "- **For real-time applications**: Use YOLO for higher FPS\n"
    markdown += "- **For accuracy-critical tasks**: Choose the model with higher mAP\n"
    markdown += "- **For edge deployment**: YOLO is more optimized for Raspberry Pi\n"
    markdown += "- **For crowded scenes**: RT-DETR may have better global context\n"
    
    table_path = output_dir / "comparison_report.md"
    table_path.write_text(markdown)
    print(f"✅ Comparison report saved: {table_path}")


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    
    print("Loading metrics...")
    yolo_metrics = load_metrics(args.yolo_metrics)
    rtdetr_metrics = load_metrics(args.rtdetr_metrics)
    
    print("\nGenerating comparison visualizations...")
    plot_map_comparison(yolo_metrics, rtdetr_metrics, args.output)
    plot_speed_comparison(yolo_metrics, rtdetr_metrics, args.output)
    plot_latency_breakdown(yolo_metrics, rtdetr_metrics, args.output)
    generate_comparison_table(yolo_metrics, rtdetr_metrics, args.output)
    
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    print(f"YOLO mAP@0.5:     {yolo_metrics['map50']:.4f}")
    print(f"RT-DETR mAP@0.5:  {rtdetr_metrics['map50']:.4f}")
    print(f"\nYOLO FPS:         {yolo_metrics['fps']:.2f}")
    print(f"RT-DETR FPS:      {rtdetr_metrics['fps']:.2f}")
    print("="*60)
    print(f"\n📊 All visualizations saved to: {args.output}")


if __name__ == "__main__":
    main()
