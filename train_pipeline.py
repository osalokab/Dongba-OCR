"""
Complete Two-Stage YOLO Training Pipeline for Dongba OCR
========================================================
Stage 1: Pre-training on 5,000 Synthetic Images (yolo_synthetic)
Stage 2: Fine-tuning on Real Historical Manuscript Data (yolo_detection)

Optimized for local training on GPU/CPU with low VRAM footprint.
"""

from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(r"c:\Users\Osama Alokab\Downloads\dongba1800\dongba1800")
SYNTH_YAML = BASE_DIR / "yolo_synthetic" / "data.yaml"
REAL_YAML  = BASE_DIR / "yolo_detection" / "data.yaml"


def train_stage1_pretrain(epochs=15, batch_size=8, imgsz=640, device=0, fraction=0.6):
    """
    Stage 1: Pre-trains YOLO on 5,000 synthetic images to learn general Dongba glyph features.
    """
    print("=" * 65)
    print("  STAGE 1: Pre-training on Synthetic Dataset (300 Batches per Epoch)")
    print("=" * 65)
    
    # Start from base YOLOv8n (nano)
    model = YOLO("yolov8n.pt")
    
    results = model.train(
        data=str(SYNTH_YAML),
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        fraction=fraction,
        amp=True,              # FP16 mixed precision for low memory
        workers=2,
        project="dongba_training",
        name="stage1_synthetic_pretrain",
        save=True,
        save_period=5,
        patience=10
    )
    
    best_weight = Path("dongba_training") / "stage1_synthetic_pretrain" / "weights" / "best.pt"
    print(f"\n[+] Stage 1 completed! Best model saved at: {best_weight}")
    return str(best_weight)


def train_stage2_finetune(pretrained_weights, epochs=50, batch_size=4, imgsz=640, device=0):
    """
    Stage 2: Fine-tunes the model on 1,440 real Dongba1800 manuscript images.
    """
    print("\n" + "=" * 65)
    print("  STAGE 2: Fine-tuning on Real Dongba1800 Dataset (1,800 images)")
    print("=" * 65)
    
    model = YOLO(pretrained_weights)
    
    results = model.train(
        data=str(REAL_YAML),
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        lr0=0.001,             # Lower learning rate for fine-tuning
        lrf=0.01,
        amp=True,
        workers=2,
        project="dongba_training",
        name="stage2_real_finetune",
        save=True,
        save_period=5,
        patience=15
    )
    
    final_weight = Path("dongba_training") / "stage2_real_finetune" / "weights" / "best.pt"
    print(f"\n[+] Stage 2 completed! Final OCR model saved at: {final_weight}")
    return str(final_weight)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Dongba OCR YOLO Training Pipeline")
    parser.add_argument("--stage", type=str, default="all", choices=["stage1", "stage2", "all"], help="Training stage to execute")
    parser.add_argument("--device", default="0", help="Device to use: 0 for GPU, 'cpu' for CPU")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (e.g. 4 or 8)")
    parser.add_argument("--epochs1", type=int, default=15, help="Stage 1 epochs")
    parser.add_argument("--epochs2", type=int, default=50, help="Stage 2 epochs")
    parser.add_argument("--fraction", type=float, default=0.6, help="Fraction of dataset to train on (0.6 = 300 batches)")
    parser.add_argument("--weights", type=str, default=None, help="Weights path for stage 2 if running separately")
    
    args = parser.parse_args()
    
    if args.stage in ["stage1", "all"]:
        best_stage1 = train_stage1_pretrain(epochs=args.epochs1, batch_size=args.batch, device=args.device, fraction=args.fraction)
    else:
        best_stage1 = args.weights
        
    if args.stage in ["stage2", "all"]:
        if not best_stage1:
            best_stage1 = "yolov8n.pt"
        train_stage2_finetune(best_stage1, epochs=args.epochs2, batch_size=max(2, args.batch//2), device=args.device)
