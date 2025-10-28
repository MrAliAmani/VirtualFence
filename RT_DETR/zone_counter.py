"""RT-DETR-based zone counter for VirtualFence.

Processes a video, detects people, tracks them, and counts entries into a defined zone.
Outputs an annotated video with bounding boxes, zone overlay, and real-time counter.

Usage:
    python RT_DETR/zone_counter.py \
        --model RT_DETR/runs/detect/virtfence_rtdetrv2s/weights/best.pt \
        --source data/input.mp4 \
        --zone-config config/fence_zone.yaml \
        --output results/rtdetr/output_annotated.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml
from ultralytics import RTDETR
from ultralytics.engine.results import Results


class ZoneCounter:
    """Track people and count entries into a rectangular zone."""
    
    def __init__(self, zone: Tuple[int, int, int, int], *, min_track_frames: int = 5):
        """
        Args:
            zone: (x1, y1, x2, y2) coordinates of the zone rectangle
        """
        self.zone = zone
        self.x1, self.y1, self.x2, self.y2 = zone
        self.track_states: Dict[int, bool] = {}  # track_id -> was_inside_zone
        self.track_frame_counts: Dict[int, int] = {}
        self.counted_ids: set[int] = set()
        self.count = 0
        self.min_track_frames = max(1, min_track_frames)
        
    def is_inside_zone(self, cx: float, cy: float) -> bool:
        """Check if centroid (cx, cy) is inside the zone."""
        return self.x1 <= cx <= self.x2 and self.y1 <= cy <= self.y2
    
    def update(self, detections: List[Tuple[int, float, float]]) -> int:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of (track_id, cx, cy) tuples
            
        Returns:
            Current entry count
        """
        active_ids = set()
        
        for track_id, cx, cy in detections:
            active_ids.add(track_id)
            is_inside = self.is_inside_zone(cx, cy)
            was_inside = self.track_states.get(track_id, False)
            self.track_frame_counts[track_id] = self.track_frame_counts.get(track_id, 0) + 1

            # Count entry once per unique ID after it has been tracked long enough
            if (
                is_inside
                and track_id not in self.counted_ids
                and self.track_frame_counts[track_id] >= self.min_track_frames
            ):
                self.count += 1
                self.counted_ids.add(track_id)

            self.track_states[track_id] = is_inside
        
        # Clean up inactive tracks
        inactive = set(self.track_states.keys()) - active_ids
        for tid in inactive:
            del self.track_states[tid]
            self.track_frame_counts.pop(tid, None)

        return self.count
    
    def draw_zone(self, frame: np.ndarray) -> np.ndarray:
        """Draw zone rectangle on frame."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (self.x1, self.y1), (self.x2, self.y2), (0, 215, 255), -1)
        blended = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)
        cv2.rectangle(blended, (self.x1, self.y1), (self.x2, self.y2), (0, 215, 255), 3)
        cv2.putText(
            blended,
            "Fence Zone",
            (self.x1 + 10, max(self.y1 - 15, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 140, 255),
            2,
        )
        return blended
    
    def draw_counter(self, frame: np.ndarray) -> np.ndarray:
        """Draw entry counter on frame."""
        text = f"Count: {self.count}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(text, font, 1.5, 3)
        cv2.rectangle(frame, (10, 10), (30 + tw, 50 + th), (0, 0, 0), -1)
        cv2.putText(frame, text, (20, 45), font, 1.5, (0, 255, 0), 3)
        return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RT-DETR zone counter")
    parser.add_argument("--model", type=Path, required=True, help="RT-DETR weights (.pt)")
    parser.add_argument("--source", type=Path, required=True, help="Input video")
    parser.add_argument("--zone", type=str, help="Zone as 'x1,y1,x2,y2'")
    parser.add_argument("--output", type=Path, required=True, help="Output video path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="IoU threshold for NMS")
    parser.add_argument("--device", default="0", help="Device (cpu, 0, 0,1)")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="Tracker config")
    parser.add_argument(
        "--zone-config",
        type=Path,
        default=Path("config/fence_zone.yaml"),
        help="YAML file with default fence zone definition",
    )
    parser.add_argument(
        "--min-track-frames",
        type=int,
        default=5,
        help="Frames a track must persist before counting to reduce ID flicker",
    )
    return parser.parse_args()


def load_zone_from_config(config_path: Path, width: int, height: int) -> Tuple[int, int, int, int]:
    if not config_path.exists():
        raise FileNotFoundError(f"Zone config not found: {config_path}")

    with config_path.open() as f:
        cfg = yaml.safe_load(f) or {}

    if "normalized" in cfg:
        norm = cfg["normalized"]
        x1 = int(norm["x1"] * width)
        y1 = int(norm["y1"] * height)
        x2 = int(norm["x2"] * width)
        y2 = int(norm["y2"] * height)
        return x1, y1, x2, y2

    if "absolute" in cfg:
        abs_cfg = cfg["absolute"]
        return int(abs_cfg["x1"]), int(abs_cfg["y1"]), int(abs_cfg["x2"]), int(abs_cfg["y2"])

    raise ValueError(f"Zone config {config_path} must define 'normalized' or 'absolute'.")


def main() -> None:
    args = parse_args()
    
    # Load model
    model = RTDETR(args.model)
    
    # Open video
    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {args.source}")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Determine zone coordinates
    if args.zone:
        zone_coords = tuple(map(int, args.zone.split(",")))
        if len(zone_coords) != 4:
            raise ValueError("Zone must be 'x1,y1,x2,y2'")
    else:
        zone_coords = load_zone_from_config(args.zone_config, width, height)
    
    # Setup output
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(args.output), fourcc, fps, (width, height))
    
    # Initialize counter
    counter = ZoneCounter(zone_coords, min_track_frames=args.min_track_frames)
    
    frame_idx = 0
    print(f"Processing {total_frames} frames from {args.source}...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run detection + tracking
        results: List[Results] = model.track(
            frame,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            tracker=args.tracker,
            persist=True,
            verbose=False,
        )
        
        # Extract detections with track IDs
        detections = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            if boxes.id is not None:
                for box, track_id in zip(boxes.xyxy.cpu().numpy(), boxes.id.cpu().numpy()):
                    x1, y1, x2, y2 = box
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    detections.append((int(track_id), cx, cy))
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(frame, f"ID:{int(track_id)}", (int(x1), int(y1) - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Update counter
        counter.update(detections)
        
        # Draw zone and counter
        frame = counter.draw_zone(frame)
        frame = counter.draw_counter(frame)
        
        # Write frame
        out.write(frame)
        
        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"  Frame {frame_idx}/{total_frames} - Count: {counter.count}")
    
    cap.release()
    out.release()
    
    print(f"\n✅ Processing complete.")
    print(f"   Total entries: {counter.count}")
    print(f"   Output saved: {args.output}")


if __name__ == "__main__":
    main()
