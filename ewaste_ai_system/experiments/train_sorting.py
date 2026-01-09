"""
Training script for multi-task sorting model.
Trains YOLOv8 with value and hazard heads.
"""

import sys
import argparse
from pathlib import Path
import json
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from sorting import create_multitask_yolo, MultiTaskYOLOTrainer
from evaluation import create_metrics_calculator, SortingMetrics
from utils import get_config, set_config, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Train multi-task sorting model")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--model-size", type=str, default="yolov8m", 
                       choices=["yolov8n", "yolov8s", "yolov8m", "yolov8l"])
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--data-dir", type=str, default="data/processed", help="Data directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="Device")
    parser.add_argument("--save-dir", type=str, default="models/sorting", help="Save directory")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use pretrained")
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze backbone")
    return parser.parse_args()


class SyntheticEWasteDataset(Dataset):
    """
    Synthetic e-waste dataset for training.
    Generates random images with labels for testing.
    """
    
    def __init__(
        self,
        num_samples: int = 1000,
        num_classes: int = 15,
        image_size: int = 640,
        include_value: bool = True,
        include_hazard: bool = True
    ):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.image_size = image_size
        self.include_value = include_value
        self.include_hazard = include_hazard
        
        # E-waste class info
        self.class_names = [
            "smartphone", "laptop", "tablet", "monitor", "keyboard",
            "mouse", "printer", "cable", "battery", "charger",
            "pcb", "hard_drive", "ram", "speaker", "other"
        ]
        
        self.value_ranges = {
            0: (15, 50), 1: (10, 40), 2: (12, 35), 3: (3, 15), 4: (0.5, 3),
            5: (0.5, 2), 6: (2, 10), 7: (2, 8), 8: (5, 25), 9: (1, 5),
            10: (20, 100), 11: (8, 30), 12: (15, 60), 13: (2, 8), 14: (0.5, 5)
        }
        
        self.hazard_levels = {
            0: 0.3, 1: 0.4, 2: 0.3, 3: 0.5, 4: 0.1,
            5: 0.1, 6: 0.4, 7: 0.2, 8: 0.9, 9: 0.2,
            10: 0.6, 11: 0.3, 12: 0.2, 13: 0.2, 14: 0.3
        }
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Generate random image (placeholder)
        image = torch.randn(3, self.image_size, self.image_size)
        
        # Random class
        class_id = np.random.randint(0, self.num_classes)
        
        # Random bounding box
        x1 = np.random.uniform(0.1, 0.5)
        y1 = np.random.uniform(0.1, 0.5)
        x2 = x1 + np.random.uniform(0.2, 0.4)
        y2 = y1 + np.random.uniform(0.2, 0.4)
        
        targets = {
            "class_ids": torch.tensor([class_id]),
            "boxes": torch.tensor([[x1, y1, x2, y2]])
        }
        
        if self.include_value:
            vmin, vmax = self.value_ranges.get(class_id, (1, 10))
            value = np.random.uniform(vmin, vmax)
            targets["value_targets"] = torch.tensor([[value]])
        
        if self.include_hazard:
            base_hazard = self.hazard_levels.get(class_id, 0.3)
            hazard = base_hazard + np.random.normal(0, 0.1)
            hazard = np.clip(hazard, 0, 1)
            targets["hazard_targets"] = {
                "hazard_score": torch.tensor([[hazard]])
            }
        
        return {"images": image, "targets": targets}


def collate_fn(batch):
    """Custom collate function for variable-sized targets."""
    images = torch.stack([item["images"] for item in batch])
    
    targets = {
        "class_ids": torch.cat([item["targets"]["class_ids"] for item in batch]),
        "value_targets": torch.cat([item["targets"]["value_targets"] for item in batch]),
        "hazard_targets": {
            "hazard_score": torch.cat([item["targets"]["hazard_targets"]["hazard_score"] for item in batch])
        }
    }
    
    return {"images": images, "targets": targets}


def setup_experiment(args):
    """Setup experiment."""
    config = get_config()
    
    config.sorting.model_size = args.model_size
    config.sorting.learning_rate = args.lr
    config.sorting.batch_size = args.batch_size
    config.sorting.epochs = args.epochs
    
    if args.device == "auto":
        config.device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        config.device = args.device
    
    set_config(config)
    
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    return config, save_dir


def train(args):
    """Main training loop."""
    logger = get_logger("TrainSorting")
    config, save_dir = setup_experiment(args)
    
    logger.info(f"Training sorting model: {args.model_size}")
    logger.info(f"Device: {config.device}")
    
    # Create datasets
    logger.info("Creating datasets...")
    train_dataset = SyntheticEWasteDataset(num_samples=5000)
    val_dataset = SyntheticEWasteDataset(num_samples=500)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    # Create model
    logger.info("Creating model...")
    try:
        model = create_multitask_yolo(
            config=config.sorting,
            pretrained=args.pretrained
        )
        
        if args.freeze_backbone:
            model._freeze_backbone()
    except ImportError as e:
        logger.warning(f"Ultralytics not available: {e}")
        logger.info("Creating mock model for demonstration...")
        model = None
    
    if model is None:
        logger.info("Skipping training without proper model")
        return None, {}
    
    # Create trainer
    trainer = MultiTaskYOLOTrainer(
        model=model,
        learning_rate=args.lr,
        device=config.device
    )
    
    # Training history
    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "value_mae": [],
        "hazard_accuracy": []
    }
    
    best_val_loss = float('inf')
    
    # Training loop
    for epoch in range(1, args.epochs + 1):
        # Train
        train_metrics = trainer.train_epoch(train_loader, epoch)
        
        # Validate
        val_metrics = trainer.validate(val_loader)
        
        # Record history
        history["epoch"].append(epoch)
        history["train_loss"].append(train_metrics.get("total_loss", 0))
        history["val_loss"].append(val_metrics.get("val_loss", 0))
        history["value_mae"].append(val_metrics.get("value_mae", 0))
        history["hazard_accuracy"].append(val_metrics.get("hazard_accuracy", 0))
        
        # Logging
        if epoch % 5 == 0 or epoch == 1:
            logger.info(
                f"Epoch {epoch}/{args.epochs} | "
                f"Train Loss: {train_metrics.get('total_loss', 0):.4f} | "
                f"Val Loss: {val_metrics.get('val_loss', 0):.4f} | "
                f"Value MAE: {val_metrics.get('value_mae', 0):.2f} | "
                f"Hazard Acc: {val_metrics.get('hazard_accuracy', 0):.3f}"
            )
        
        # Save best model
        if val_metrics.get("val_loss", float('inf')) < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            model.save(str(save_dir / "best_model.pt"))
    
    # Save final model and history
    model.save(str(save_dir / "final_model.pt"))
    
    with open(save_dir / "training_history.json", 'w') as f:
        json.dump(history, f, indent=2)
    
    logger.info(f"Training complete. Best val loss: {best_val_loss:.4f}")
    logger.info(f"Models saved to {save_dir}")
    
    return model, history


if __name__ == "__main__":
    args = parse_args()
    train(args)
