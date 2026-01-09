"""
Improved training script with pretrained models for better accuracy.
Uses ResNet50 backbone with multi-task heads for classification, value, and hazard estimation.
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from datetime import datetime
import json
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, confusion_matrix

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.logger import get_logger


# E-waste class mapping
EWASTE_CLASSES = [
    "Battery", "Keyboard", "Microwave", "Mobile", "Mouse",
    "PCB", "Player", "Printer", "Television", "Washing Machine"
]

# Value estimates (USD per item)
VALUE_ESTIMATES = {
    "Battery": 5.0, "Keyboard": 2.0, "Microwave": 15.0, "Mobile": 35.0,
    "Mouse": 1.0, "PCB": 50.0, "Player": 8.0, "Printer": 10.0,
    "Television": 20.0, "Washing Machine": 25.0
}

# Hazard levels (0-1 scale)
HAZARD_LEVELS = {
    "Battery": 0.9, "Keyboard": 0.1, "Microwave": 0.4, "Mobile": 0.3,
    "Mouse": 0.1, "PCB": 0.6, "Player": 0.2, "Printer": 0.4,
    "Television": 0.5, "Washing Machine": 0.3
}


class EWasteDataset(Dataset):
    """Dataset for e-waste image classification."""
    
    def __init__(self, root_dir: str, split: str = "train", transform=None):
        self.root_dir = Path(root_dir) / split
        self.transform = transform
        self.samples = []
        self.labels = []
        self.class_names = EWASTE_CLASSES
        
        for class_idx, class_name in enumerate(self.class_names):
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                continue
            
            images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
            for img_path in images:
                self.samples.append(str(img_path))
                self.labels.append(class_idx)
        
        print(f"Loaded {len(self.samples)} samples from {split} split")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            image = Image.new("RGB", (224, 224), (128, 128, 128))
        
        if self.transform:
            image = self.transform(image)
        
        class_name = self.class_names[label]
        value = VALUE_ESTIMATES.get(class_name, 10.0)
        hazard = HAZARD_LEVELS.get(class_name, 0.3)
        
        return {
            "image": image,
            "label": label,
            "value": torch.tensor(value, dtype=torch.float32),
            "hazard": torch.tensor(hazard, dtype=torch.float32)
        }


class MultiTaskResNet(nn.Module):
    """Pretrained ResNet50 with multi-task heads."""
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        
        # Load pretrained ResNet50
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        
        # Get feature dimension
        self.feature_dim = self.backbone.fc.in_features
        
        # Remove original classifier
        self.backbone.fc = nn.Identity()
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )
        
        # Value estimation head
        self.value_head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
        # Hazard estimation head
        self.hazard_head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        features = self.backbone(x)
        
        class_logits = self.classifier(features)
        value_pred = self.value_head(features)
        hazard_pred = self.hazard_head(features)
        
        return {
            "class_logits": class_logits,
            "value_pred": value_pred,
            "hazard_pred": hazard_pred,
            "features": features
        }


def train_epoch(model, loader, optimizer, criterion, device, scaler=None):
    """Train for one epoch with mixed precision."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        values = batch["value"].to(device)
        hazards = batch["hazard"].to(device)
        
        optimizer.zero_grad()
        
        if scaler:
            with torch.amp.autocast(device_type='cuda'):
                outputs = model(images)
                cls_loss = criterion(outputs["class_logits"], labels)
                value_loss = nn.MSELoss()(outputs["value_pred"].squeeze(), values)
                hazard_loss = nn.MSELoss()(outputs["hazard_pred"].squeeze(), hazards)
                loss = cls_loss + 0.1 * value_loss + 0.1 * hazard_loss
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            cls_loss = criterion(outputs["class_logits"], labels)
            value_loss = nn.MSELoss()(outputs["value_pred"].squeeze(), values)
            hazard_loss = nn.MSELoss()(outputs["hazard_pred"].squeeze(), hazards)
            loss = cls_loss + 0.1 * value_loss + 0.1 * hazard_loss
            
            loss.backward()
            optimizer.step()
        
        total_loss += loss.item()
        
        _, predicted = outputs["class_logits"].max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    accuracy = 100. * correct / total
    f1 = f1_score(all_labels, all_preds, average='macro') * 100
    
    return {
        "loss": total_loss / len(loader),
        "accuracy": accuracy,
        "f1_macro": f1
    }


def evaluate(model, loader, criterion, device):
    """Comprehensive evaluation with all metrics."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    value_errors = []
    hazard_errors = []
    
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            values = batch["value"].to(device)
            hazards = batch["hazard"].to(device)
            
            outputs = model(images)
            
            cls_loss = criterion(outputs["class_logits"], labels)
            total_loss += cls_loss.item()
            
            _, predicted = outputs["class_logits"].max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            value_errors.extend((outputs["value_pred"].squeeze() - values).abs().cpu().tolist())
            hazard_errors.extend((outputs["hazard_pred"].squeeze() - hazards).abs().cpu().tolist())
    
    accuracy = 100. * sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
    
    # Compute all metrics
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0) * 100
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0) * 100
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0) * 100
    f1_weighted = f1_score(all_labels, all_preds, average='weighted', zero_division=0) * 100
    
    return {
        "loss": total_loss / len(loader),
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "f1_weighted": f1_weighted,
        "value_mae": np.mean(value_errors),
        "hazard_mae": np.mean(hazard_errors),
        "all_preds": all_preds,
        "all_labels": all_labels
    }


def main():
    logger = get_logger("ImprovedTraining")
    
    # Configuration
    data_root = Path(__file__).parent.parent / "data" / "raw" / "modified-dataset"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 32
    num_epochs = 25  # More epochs for better convergence
    learning_rate = 1e-4  # Lower LR for pretrained model
    
    logger.info(f"Data root: {data_root}")
    logger.info(f"Device: {device}")
    logger.info(f"Training with pretrained ResNet50")
    
    # Strong augmentation for training
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.1)
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Load FULL dataset (no sampling limit)
    logger.info("Loading datasets (full)...")
    train_dataset = EWasteDataset(data_root, "train", train_transform)
    val_dataset = EWasteDataset(data_root, "val", test_transform)
    test_dataset = EWasteDataset(data_root, "test", test_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                             num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Model with pretrained backbone
    logger.info("Creating model with pretrained ResNet50...")
    model = MultiTaskResNet(num_classes=len(EWASTE_CLASSES)).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer with different LR for backbone vs heads
    backbone_params = list(model.backbone.parameters())
    head_params = list(model.classifier.parameters()) + \
                  list(model.value_head.parameters()) + \
                  list(model.hazard_head.parameters())
    
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": learning_rate * 0.1},  # Lower LR for pretrained
        {"params": head_params, "lr": learning_rate}
    ], weight_decay=1e-4)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    
    # Mixed precision for faster training
    scaler = torch.amp.GradScaler() if device == "cuda" else None
    
    # Training
    logger.info("="*60)
    logger.info("STARTING TRAINING")
    logger.info("="*60)
    
    best_f1 = 0
    best_acc = 0
    history = {"train_loss": [], "train_acc": [], "train_f1": [], 
               "val_loss": [], "val_acc": [], "val_f1": []}
    
    for epoch in range(1, num_epochs + 1):
        train_metrics = train_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        
        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["train_f1"].append(train_metrics["f1_macro"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["f1_macro"])
        
        logger.info(
            f"Epoch {epoch:2d}/{num_epochs} | "
            f"Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.2f}%, F1: {train_metrics['f1_macro']:.2f}% | "
            f"Val Acc: {val_metrics['accuracy']:.2f}%, F1: {val_metrics['f1_macro']:.2f}%"
        )
        
        # Save best model based on F1
        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            best_acc = val_metrics["accuracy"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_f1": best_f1,
                "val_acc": best_acc
            }, "best_ewaste_model_resnet.pt")
            logger.info(f"  → New best model saved! F1: {best_f1:.2f}%")
    
    # Load best model for final evaluation
    logger.info("\n" + "="*60)
    logger.info("FINAL EVALUATION ON TEST SET")
    logger.info("="*60)
    
    checkpoint = torch.load("best_ewaste_model_resnet.pt", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    test_metrics = evaluate(model, test_loader, criterion, device)
    
    # Print comprehensive results
    logger.info(f"\n{'='*60}")
    logger.info("FINAL RESULTS")
    logger.info(f"{'='*60}")
    logger.info(f"Classification Accuracy:  {test_metrics['accuracy']:.2f}%")
    logger.info(f"Precision (Macro):        {test_metrics['precision_macro']:.2f}%")
    logger.info(f"Recall (Macro):           {test_metrics['recall_macro']:.2f}%")
    logger.info(f"F1-Score (Macro):         {test_metrics['f1_macro']:.2f}%")
    logger.info(f"F1-Score (Weighted):      {test_metrics['f1_weighted']:.2f}%")
    logger.info(f"Value Estimation MAE:     ${test_metrics['value_mae']:.2f}")
    logger.info(f"Hazard Estimation MAE:    {test_metrics['hazard_mae']:.4f}")
    logger.info(f"Best Validation F1:       {best_f1:.2f}%")
    logger.info(f"{'='*60}")
    
    # Per-class classification report
    logger.info("\nPer-Class Classification Report:")
    print(classification_report(
        test_metrics["all_labels"], 
        test_metrics["all_preds"],
        target_names=EWASTE_CLASSES,
        digits=3
    ))
    
    # Save comprehensive results
    results = {
        "timestamp": datetime.now().isoformat(),
        "model": "ResNet50 (pretrained)",
        "epochs": num_epochs,
        "test_accuracy": test_metrics["accuracy"],
        "test_precision_macro": test_metrics["precision_macro"],
        "test_recall_macro": test_metrics["recall_macro"],
        "test_f1_macro": test_metrics["f1_macro"],
        "test_f1_weighted": test_metrics["f1_weighted"],
        "test_value_mae": test_metrics["value_mae"],
        "test_hazard_mae": test_metrics["hazard_mae"],
        "best_val_f1": best_f1,
        "best_val_accuracy": best_acc,
        "history": history,
        "classes": EWASTE_CLASSES,
        "device": device,
        "confusion_matrix": confusion_matrix(
            test_metrics["all_labels"], 
            test_metrics["all_preds"]
        ).tolist()
    }
    
    with open("improved_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nResults saved to improved_results.json")
    
    return results


if __name__ == "__main__":
    main()
