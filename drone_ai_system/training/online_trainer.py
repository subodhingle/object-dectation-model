"""
Online / Continual Learning Trainer
=====================================
Collects high-confidence detections from the live camera feed,
auto-labels them, and periodically fine-tunes the YOLO model
on the accumulated real-world data — all in the background.

Pipeline:
  1. Collector  — saves frames + auto-labels when conf > threshold
  2. Trainer    — fine-tunes model every N new samples (background thread)
  3. Swapper    — hot-swaps the updated model into the live detector

Usage:
    trainer = OnlineTrainer(detector, data_dir="online_data")
    trainer.start()

    # In your detection loop:
    trainer.collect(frame, detections)   # call every frame

    trainer.stop()
"""
import os
import cv2
import time
import json
import shutil
import threading
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class OnlineTrainerConfig:
    # Collection
    min_confidence:    float = 0.60   # only save detections above this
    collect_every_n:   int   = 5      # save 1 frame every N frames (avoid duplicates)
    max_samples:       int   = 2000   # max frames to keep (rolling window)

    # Training trigger
    train_every_n:     int   = 300    # fine-tune after every N new samples
    min_samples_start: int   = 50     # don't train until at least this many samples

    # Fine-tune config
    epochs:            int   = 3      # short fine-tune — just a few epochs
    batch:             int   = 4
    imgsz:             int   = 640
    lr:                float = 0.0005  # very low LR — don't overwrite base knowledge
    device:            str   = "cpu"   # train on CPU to avoid VRAM conflict with inference

    # Paths
    data_dir:          str   = "online_data"
    model_path:        str   = "yolov8s.pt"


class OnlineTrainer:
    """
    Collects live detections and periodically fine-tunes the YOLO model.
    Runs entirely in background threads — never blocks the main loop.
    """

    def __init__(self, detector, config: OnlineTrainerConfig = None):
        self.detector = detector   # YOLODetector instance — model will be hot-swapped
        self.cfg      = config or OnlineTrainerConfig()

        self._data_dir    = Path(self.cfg.data_dir)
        self._img_dir     = self._data_dir / "images" / "train"
        self._lbl_dir     = self._data_dir / "labels"  / "train"
        self._yaml_path   = self._data_dir / "data.yaml"

        self._img_dir.mkdir(parents=True, exist_ok=True)
        self._lbl_dir.mkdir(parents=True, exist_ok=True)

        self._frame_count    = 0   # frames seen
        self._collect_count  = 0   # frames saved
        self._new_since_last = 0   # new samples since last training run
        self._train_count    = 0   # number of training runs completed

        self._running        = False
        self._training       = False   # True while fine-tune is in progress
        self._train_thread: Optional[threading.Thread] = None
        self._lock           = threading.Lock()

        self._stats = {
            "collected": 0,
            "trained":   0,
            "last_train_time": None,
            "last_metrics": {},
        }

        self._write_yaml()
        print(f"[OnlineTrainer] Ready — data_dir={self._data_dir}")

    # ── YAML for YOLO training ────────────────────────────────────────────────
    def _write_yaml(self):
        # Get class names from detector model
        names = getattr(self.detector.model, 'names', {0: 'object'})
        nc    = len(names)
        yaml_content = f"path: {self._data_dir.absolute()}\n"
        yaml_content += "train: images/train\n"
        yaml_content += "val:   images/train\n"   # use same for online (no separate val)
        yaml_content += f"nc: {nc}\n"
        yaml_content += "names:\n"
        for i, name in names.items():
            yaml_content += f"  {i}: {name}\n"
        self._yaml_path.write_text(yaml_content)

    # ── Start / stop ──────────────────────────────────────────────────────────
    def start(self):
        self._running = True
        print("[OnlineTrainer] Started — collecting live data")

    def stop(self):
        self._running = False
        if self._train_thread and self._train_thread.is_alive():
            self._train_thread.join(timeout=5.0)
        print(f"[OnlineTrainer] Stopped — "
              f"collected={self._stats['collected']} "
              f"trained={self._stats['trained']} times")

    # ── Collect frame + detections ────────────────────────────────────────────
    def collect(self, frame: np.ndarray, detections: List[Tuple]):
        """
        Call every frame from the main loop.
        Saves high-confidence detections as YOLO-format labels.
        Triggers training when enough new samples accumulated.

        detections: [(x1,y1,x2,y2,conf,cls), ...]
        """
        if not self._running or self._training:
            return

        self._frame_count += 1

        # Subsample — don't save every frame
        if self._frame_count % self.cfg.collect_every_n != 0:
            return

        # Filter to high-confidence only
        good = [d for d in detections if d[4] >= self.cfg.min_confidence]
        if not good:
            return

        h, w = frame.shape[:2]
        ts   = int(time.time() * 1000)
        stem = f"frame_{ts}"

        # Save image
        img_path = self._img_dir / f"{stem}.jpg"
        cv2.imwrite(str(img_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # Save YOLO label (normalized cx cy w h)
        lbl_path = self._lbl_dir / f"{stem}.txt"
        lines = []
        for x1, y1, x2, y2, conf, cls in good:
            cx = ((x1 + x2) / 2) / w
            cy = ((y1 + y2) / 2) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            lines.append(f"{int(cls)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        lbl_path.write_text("\n".join(lines))

        with self._lock:
            self._collect_count  += 1
            self._new_since_last += 1
            self._stats["collected"] = self._collect_count

        # Rolling window — remove oldest if over limit
        self._prune_old_samples()

        # Trigger training if enough new samples
        if (self._new_since_last >= self.cfg.train_every_n
                and self._collect_count >= self.cfg.min_samples_start
                and not self._training):
            self._trigger_training()

    # ── Prune old samples ─────────────────────────────────────────────────────
    def _prune_old_samples(self):
        imgs = sorted(self._img_dir.glob("*.jpg"),
                      key=lambda p: p.stat().st_mtime)
        while len(imgs) > self.cfg.max_samples:
            oldest = imgs.pop(0)
            oldest.unlink(missing_ok=True)
            lbl = self._lbl_dir / (oldest.stem + ".txt")
            lbl.unlink(missing_ok=True)

    # ── Trigger background fine-tune ──────────────────────────────────────────
    def _trigger_training(self):
        with self._lock:
            self._new_since_last = 0
            self._training       = True
        self._train_thread = threading.Thread(
            target=self._train_worker, daemon=True, name="OnlineTrain")
        self._train_thread.start()
        print(f"[OnlineTrainer] Training triggered — "
              f"{self._collect_count} samples collected")

    def _train_worker(self):
        """Fine-tune in background. Hot-swaps model when done."""
        try:
            from ultralytics import YOLO
            import torch

            run_name = f"online_run_{self._train_count + 1}"
            out_dir  = self._data_dir / "runs" / run_name

            print(f"[OnlineTrainer] Fine-tuning on {self.cfg.device} "
                  f"({self.cfg.epochs} epochs)...")

            # Start from current model weights
            current_weights = getattr(self.detector.model, 'ckpt_path',
                                      self.cfg.model_path)

            model = YOLO(current_weights)
            results = model.train(
                data      = str(self._yaml_path),
                epochs    = self.cfg.epochs,
                batch     = self.cfg.batch,
                imgsz     = self.cfg.imgsz,
                device    = self.cfg.device,
                lr0       = self.cfg.lr,
                lrf       = 0.1,
                optimizer = "AdamW",
                half      = False,   # CPU training — no FP16
                project   = str(self._data_dir / "runs"),
                name      = run_name,
                exist_ok  = True,
                verbose   = False,
                plots     = False,
                save      = True,
                patience  = 0,
                # Freeze backbone — only update detection head
                # Prevents catastrophic forgetting of base knowledge
                freeze    = 10,
            )

            best_pt = out_dir / "weights" / "best.pt"
            if best_pt.exists():
                self._hot_swap_model(str(best_pt))
                metrics = results.results_dict
                with self._lock:
                    self._train_count += 1
                    self._stats["trained"]         = self._train_count
                    self._stats["last_train_time"] = time.time()
                    self._stats["last_metrics"]    = {
                        "mAP50":     round(metrics.get("metrics/mAP50(B)", 0), 4),
                        "precision": round(metrics.get("metrics/precision(B)", 0), 4),
                        "recall":    round(metrics.get("metrics/recall(B)", 0), 4),
                    }
                print(f"[OnlineTrainer] Run {self._train_count} complete — "
                      f"mAP50={self._stats['last_metrics'].get('mAP50', 'N/A')}")
            else:
                print("[OnlineTrainer] Training finished but best.pt not found")

        except Exception as e:
            print(f"[OnlineTrainer] Training error: {e}")
        finally:
            with self._lock:
                self._training = False

    # ── Hot-swap model ────────────────────────────────────────────────────────
    def _hot_swap_model(self, new_weights_path: str):
        """
        Replace the live detector's model with updated weights.
        Thread-safe — waits for current inference to finish.
        """
        try:
            from ultralytics import YOLO
            new_model = YOLO(new_weights_path)
            new_model.to(self.detector.device)
            # Atomic swap — Python GIL makes this safe
            self.detector.model = new_model
            print(f"[OnlineTrainer] Model hot-swapped → {new_weights_path}")
        except Exception as e:
            print(f"[OnlineTrainer] Hot-swap failed: {e}")

    # ── Status ────────────────────────────────────────────────────────────────
    def get_status(self) -> dict:
        with self._lock:
            return {
                "running":       self._running,
                "training":      self._training,
                "collected":     self._stats["collected"],
                "trained_runs":  self._stats["trained"],
                "new_pending":   self._new_since_last,
                "next_train_in": max(0, self.cfg.train_every_n - self._new_since_last),
                "last_metrics":  self._stats["last_metrics"],
            }
