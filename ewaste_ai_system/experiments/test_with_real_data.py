"""
Test script for E-Waste AI System with real data.
Tests the sorting model on the modified-dataset.
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datetime import datetime
import json

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.config import get_config
from utils.logger import get_logger


# E-waste class mapping (from dataset folder names)
EWASTE_CLASSES = [
    "Battery",
    "Keyboard", 
    "Microwave",
    "Mobile",
    "Mouse",
    "PCB",
    "Player",
    "Printer",
    "Television",
    "Washing Machine"
]

# Value estimates (USD per item, based on typical recycling values)
VALUE_ESTIMATES = {
    "Battery": 5.0,
    "Keyboard": 2.0,
    "Microwave": 15.0,
    "Mobile": 35.0,
    "Mouse": 1.0,
    "PCB": 50.0,
    "Player": 8.0,
    "Printer": 10.0,
    "Television": 20.0,
    "Washing Machine": 25.0
}

# Hazard levels (0-1 scale)
HAZARD_LEVELS = {
    "Battery": 0.9,
    "Keyboard": 0.1,
    "Microwave": 0.4,
    "Mobile": 0.3,
    "Mouse": 0.1,
    "PCB": 0.6,
    "Player": 0.2,
    "Printer": 0.4,
    "Television": 0.5,
    "Washing Machine": 0.3
}


class EWasteDataset(Dataset):
    """Dataset for e-waste image classification."""
    
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        transform=None,
        max_samples_per_class: int = None
    ):
        self.root_dir = Path(root_dir) / split
        self.transform = transform
        self.samples = []
        self.labels = []
        self.class_names = EWASTE_CLASSES
        
        # Load samples from each class folder
        for class_idx, class_name in enumerate(self.class_names):
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                print(f"Warning: Class directory not found: {class_dir}")
                continue
            
            images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
            
            if max_samples_per_class:
                images = images[:max_samples_per_class]
            
            for img_path in images:
                self.samples.append(str(img_path))
                self.labels.append(class_idx)
        
        print(f"Loaded {len(self.samples)} samples from {split} split")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            image = Image.new("RGB", (224, 224), (128, 128, 128))
        
        if self.transform:
            image = self.transform(image)
        
        # Get value and hazard for this class
        class_name = self.class_names[label]
        value = VALUE_ESTIMATES.get(class_name, 10.0)
        hazard = HAZARD_LEVELS.get(class_name, 0.3)
        
        return {
            "image": image,
            "label": label,
            "value": torch.tensor(value, dtype=torch.float32),
            "hazard": torch.tensor(hazard, dtype=torch.float32),
            "path": img_path
        }


class SimpleClassifier(nn.Module):
    """Simple CNN classifier for e-waste classification."""
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        
        self.classifier = nn.Linear(256, num_classes)
        self.value_head = nn.Linear(256, 1)
        self.hazard_head = nn.Linear(256, 1)
    
    def forward(self, x):
        features = self.features(x)
        features = features.view(features.size(0), -1)
        
        class_logits = self.classifier(features)
        value_pred = self.value_head(features)
        hazard_pred = torch.sigmoid(self.hazard_head(features))
        
        return {
            "class_logits": class_logits,
            "value_pred": value_pred,
            "hazard_pred": hazard_pred,
            "features": features
        }


def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        values = batch["value"].to(device)
        hazards = batch["hazard"].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        
        # Classification loss
        cls_loss = criterion(outputs["class_logits"], labels)
        
        # Value loss
        value_loss = nn.MSELoss()(outputs["value_pred"].squeeze(), values)
        
        # Hazard loss
        hazard_loss = nn.MSELoss()(outputs["hazard_pred"].squeeze(), hazards)
        
        # Combined loss
        loss = cls_loss + 0.1 * value_loss + 0.1 * hazard_loss
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        _, predicted = outputs["class_logits"].max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    return {
        "loss": total_loss / len(loader),
        "accuracy": 100. * correct / total
    }


def evaluate(model, loader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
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
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Value and hazard errors
            value_errors.extend(
                (outputs["value_pred"].squeeze() - values).abs().cpu().tolist()
            )
            hazard_errors.extend(
                (outputs["hazard_pred"].squeeze() - hazards).abs().cpu().tolist()
            )
    
    return {
        "loss": total_loss / len(loader),
        "accuracy": 100. * correct / total,
        "value_mae": np.mean(value_errors),
        "hazard_mae": np.mean(hazard_errors)
    }


def main():
    logger = get_logger("TestRealData")
    
    # Configuration
    data_root = Path(__file__).parent.parent / "data" / "raw" / "modified-dataset"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 32
    num_epochs = 10
    learning_rate = 0.001
    
    logger.info(f"Data root: {data_root}")
    logger.info(f"Device: {device}")
    
    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Datasets
    logger.info("Loading datasets...")
    train_dataset = EWasteDataset(data_root, "train", train_transform, max_samples_per_class=50)
    val_dataset = EWasteDataset(data_root, "val", test_transform)
    test_dataset = EWasteDataset(data_root, "test", test_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Model
    logger.info("Creating model...")
    model = SimpleClassifier(num_classes=len(EWASTE_CLASSES)).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    # Training
    logger.info("Starting training...")
    best_acc = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    for epoch in range(1, num_epochs + 1):
        train_metrics = train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        
        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        
        logger.info(
            f"Epoch {epoch}/{num_epochs} | "
            f"Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.2f}%"
        )
        
        if val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            torch.save(model.state_dict(), "best_ewaste_model.pt")
    
    # Final evaluation on test set
    logger.info("\nEvaluating on test set...")
    test_metrics = evaluate(model, test_loader, criterion, device)
    
    logger.info("\n" + "="*50)
    logger.info("FINAL TEST RESULTS")
    logger.info("="*50)
    logger.info(f"Classification Accuracy: {test_metrics['accuracy']:.2f}%")
    logger.info(f"Value Estimation MAE: ${test_metrics['value_mae']:.2f}")
    logger.info(f"Hazard Estimation MAE: {test_metrics['hazard_mae']:.4f}")
    logger.info(f"Best Validation Accuracy: {best_acc:.2f}%")
    
    # Save results
    results = {
        "timestamp": datetime.now().isoformat(),
        "test_accuracy": test_metrics["accuracy"],
        "test_value_mae": test_metrics["value_mae"],
        "test_hazard_mae": test_metrics["hazard_mae"],
        "best_val_accuracy": best_acc,
        "history": history,
        "classes": EWASTE_CLASSES,
        "device": device,
        "epochs": num_epochs
    }
    
    with open("test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nResults saved to test_results.json")
    
    return results


if __name__ == "__main__":
    main()
