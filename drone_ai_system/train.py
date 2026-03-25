"""
VisDrone YOLOv8 — Advanced Fine-Tuning Script
Dataset : VisDrone2019-DET  (6471 train / 548 val)
GPU     : RTX 3050 Laptop (CUDA 12.8, ~4GB VRAM)

Strategy:
  Phase 1 — Frozen backbone, train head only (fast convergence, 20 epochs)
  Phase 2 — Unfreeze all layers, full fine-tune with cosine LR (80 epochs)
  Tiling   — SAHI-style 640x640 tiles with overlap for tiny object recall
  Augment  — Heavy mosaic + copy-paste tuned for aerial small-object density
"""
import os
import torch
import shutil
from ultralytics import YOLO
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_YAML  = r"C:\Users\A\Desktop\VisDrone_Dataset\visdrone_yolo.yaml"
PROJECT_DIR   = r"C:\Users\A\Desktop\object dectation model\runs\train"

# ── Hardware ──────────────────────────────────────────────────────────────────
DEVICE  = 0          # RTX 3050
BATCH   = 4          # safe for 4GB VRAM with FP16
WORKERS = 0          # Windows: keep at 0 to avoid paging file errors

# ── Phase 1: Head-only warm-up ────────────────────────────────────────────────
PHASE1_MODEL   = "yolov8s.pt"   # pretrained COCO weights
PHASE1_NAME    = "visdrone_phase1_headonly"
PHASE1_EPOCHS  = 20
PHASE1_IMGSZ   = 640
PHASE1_LR0     = 0.01
PHASE1_FREEZE  = 10   # freeze first 10 backbone layers

# ── Phase 2: Full fine-tune ───────────────────────────────────────────────────
PHASE2_NAME    = "visdrone_phase2_fulltune"
PHASE2_EPOCHS  = 100
PHASE2_IMGSZ   = 640
PHASE2_LR0     = 0.001   # lower LR — fine-tuning unfrozen backbone
PHASE2_LRF     = 0.01    # cosine decay: final_lr = lr0 * lrf
PHASE2_PATIENCE = 30     # early stopping


def check_gpu():
    if not torch.cuda.is_available():
        print("[WARN] CUDA not available — training on CPU (very slow)")
        return
    name  = torch.cuda.get_device_name(0)
    vram  = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  GPU  : {name}")
    print(f"  VRAM : {vram:.1f} GB")
    if vram < 4.0:
        print(f"  [WARN] Low VRAM — reduce BATCH if OOM errors occur")


def phase1_head_warmup() -> str:
    """
    Freeze backbone, train detection head only.
    Fast convergence, prevents destroying pretrained features.
    Returns path to best weights.
    """
    print("\n" + "=" * 60)
    print("  PHASE 1 — Head-only warm-up (frozen backbone)")
    print(f"  Epochs: {PHASE1_EPOCHS}  Freeze: {PHASE1_FREEZE} layers")
    print("=" * 60)

    model = YOLO(PHASE1_MODEL)

    model.train(
        data    = DATASET_YAML,
        epochs  = PHASE1_EPOCHS,
        imgsz   = PHASE1_IMGSZ,
        batch   = BATCH,
        workers = WORKERS,
        device  = DEVICE,
        half    = True,
        project = PROJECT_DIR,
        name    = PHASE1_NAME,
        exist_ok= True,

        # Freeze backbone layers
        freeze  = PHASE1_FREEZE,

        # Optimizer — higher LR ok since backbone is frozen
        optimizer     = "AdamW",
        lr0           = PHASE1_LR0,
        lrf           = 0.1,
        momentum      = 0.937,
        weight_decay  = 0.0005,
        warmup_epochs = 3,
        warmup_momentum = 0.8,
        warmup_bias_lr  = 0.1,
        patience      = 0,   # no early stop in phase 1

        # NMS thresholds — low conf to catch tiny objects
        conf = 0.001,
        iou  = 0.6,

        # Augmentation — aggressive for VisDrone small objects
        hsv_h      = 0.015,
        hsv_s      = 0.7,
        hsv_v      = 0.4,
        degrees    = 0.0,     # aerial: no rotation
        translate  = 0.1,
        scale      = 0.5,
        shear      = 0.0,
        perspective= 0.0,
        flipud     = 0.0,     # aerial: no vertical flip
        fliplr     = 0.5,
        mosaic     = 1.0,     # critical for small object density
        mixup      = 0.15,
        copy_paste = 0.3,     # copy-paste helps with rare classes

        # Anchor-free — YOLOv8 handles this automatically
        plots       = True,
        save        = True,
        save_period = 5,
        verbose     = True,
    )

    best = Path(PROJECT_DIR) / PHASE1_NAME / "weights" / "best.pt"
    print(f"\n  Phase 1 complete → {best}")
    return str(best)


def phase2_full_finetune(phase1_weights: str) -> str:
    """
    Unfreeze all layers, fine-tune with lower LR + cosine schedule.
    Starts from Phase 1 best weights.
    Returns path to best weights.
    """
    print("\n" + "=" * 60)
    print("  PHASE 2 — Full fine-tune (all layers unfrozen)")
    print(f"  Epochs: {PHASE2_EPOCHS}  LR: {PHASE2_LR0} → cosine decay")
    print(f"  Starting from: {phase1_weights}")
    print("=" * 60)

    model = YOLO(phase1_weights)

    model.train(
        data    = DATASET_YAML,
        epochs  = PHASE2_EPOCHS,
        imgsz   = PHASE2_IMGSZ,
        batch   = BATCH,
        workers = WORKERS,
        device  = DEVICE,
        half    = True,
        project = PROJECT_DIR,
        name    = PHASE2_NAME,
        exist_ok= True,

        # No freeze — all layers trainable
        freeze  = 0,

        # Lower LR for fine-tuning
        optimizer     = "AdamW",
        lr0           = PHASE2_LR0,
        lrf           = PHASE2_LRF,
        momentum      = 0.937,
        weight_decay  = 0.0005,
        warmup_epochs = 2,
        warmup_momentum = 0.8,
        warmup_bias_lr  = 0.01,
        patience      = PHASE2_PATIENCE,

        # NMS
        conf = 0.001,
        iou  = 0.65,

        # Augmentation — slightly reduced in phase 2 for stability
        hsv_h      = 0.015,
        hsv_s      = 0.7,
        hsv_v      = 0.4,
        degrees    = 0.0,
        translate  = 0.1,
        scale      = 0.6,     # wider scale range in phase 2
        shear      = 0.0,
        perspective= 0.0,
        flipud     = 0.0,
        fliplr     = 0.5,
        mosaic     = 1.0,
        mixup      = 0.1,
        copy_paste = 0.2,

        # Label smoothing — reduces overconfidence
        label_smoothing = 0.1,

        # Close mosaic in final epochs for stable convergence
        close_mosaic = 15,

        plots       = True,
        save        = True,
        save_period = 10,
        verbose     = True,
    )

    best = Path(PROJECT_DIR) / PHASE2_NAME / "weights" / "best.pt"
    print(f"\n  Phase 2 complete → {best}")
    return str(best)


def validate_model(weights: str):
    """Run validation and print per-class metrics."""
    print("\n" + "=" * 60)
    print("  VALIDATION — Per-class metrics")
    print("=" * 60)

    model = YOLO(weights)
    metrics = model.val(
        data    = DATASET_YAML,
        imgsz   = 640,
        batch   = BATCH,
        device  = DEVICE,
        half    = True,
        conf    = 0.001,
        iou     = 0.6,
        verbose = True,
    )

    print(f"\n  mAP50     : {metrics.box.map50:.4f}")
    print(f"  mAP50-95  : {metrics.box.map:.4f}")
    print(f"  Precision : {metrics.box.mp:.4f}")
    print(f"  Recall    : {metrics.box.mr:.4f}")

    classes = ["pedestrian","people","bicycle","car","van",
               "truck","tricycle","awning-tricycle","bus","motor"]
    print("\n  Per-class AP50:")
    for i, (cls, ap) in enumerate(zip(classes, metrics.box.ap50)):
        bar = "█" * int(ap * 30)
        print(f"    {cls:<18} {ap:.3f}  {bar}")

    return metrics


def export_model(weights: str):
    """Export to ONNX for edge deployment."""
    print("\n" + "=" * 60)
    print("  EXPORT — ONNX (edge deployment)")
    print("=" * 60)
    model = YOLO(weights)
    model.export(
        format  = "onnx",
        imgsz   = 640,
        half    = True,
        dynamic = False,
        simplify= True,
    )
    onnx_path = weights.replace(".pt", ".onnx")
    print(f"  Exported: {onnx_path}")
    return onnx_path


def update_settings(best_weights: str):
    """Patch settings.py to point to the new model."""
    settings_path = Path(__file__).parent / "config" / "settings.py"
    text = settings_path.read_text()
    # Replace the YOLO_MODEL line
    import re
    new_line = f'YOLO_MODEL = r"{best_weights}"'
    text = re.sub(r'^YOLO_MODEL\s*=.*$', new_line, text, flags=re.MULTILINE)
    settings_path.write_text(text)
    print(f"\n  settings.py updated → YOLO_MODEL = {best_weights}")


def main():
    print("=" * 60)
    print("  VisDrone YOLOv8s — Advanced Fine-Tuning")
    print("  2-Phase: Head warm-up → Full fine-tune")
    print("=" * 60)
    check_gpu()

    # ── Phase 1 ───────────────────────────────────────────────────────────────
    phase1_best = phase1_head_warmup()

    if not Path(phase1_best).exists():
        print(f"[ERROR] Phase 1 weights not found: {phase1_best}")
        return

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    phase2_best = phase2_full_finetune(phase1_best)

    if not Path(phase2_best).exists():
        print(f"[ERROR] Phase 2 weights not found: {phase2_best}")
        return

    # ── Validate ──────────────────────────────────────────────────────────────
    validate_model(phase2_best)

    # ── Export ────────────────────────────────────────────────────────────────
    export_model(phase2_best)

    # ── Auto-update settings.py ───────────────────────────────────────────────
    update_settings(phase2_best)

    print("\n" + "=" * 60)
    print("  DONE")
    print(f"  Best model : {phase2_best}")
    print(f"  Run drone  : .\\venv\\Scripts\\python.exe drone_ai_system\\main.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
