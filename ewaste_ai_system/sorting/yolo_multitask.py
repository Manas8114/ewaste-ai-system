"""
Multi-Task YOLOv8 module for E-Waste AI System.
Extends YOLOv8 with value and hazard estimation heads.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import numpy as np

try:
    from ultralytics import YOLO
    from ultralytics.nn.modules import Conv, C2f, SPPF
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False

from sorting.value_head import ValueHead, create_value_head
from sorting.hazard_head import HazardHead, create_hazard_head
from utils.config import get_config, SortingConfig
from utils.logger import get_logger


class MultiTaskYOLO(nn.Module):
    """
    Multi-task YOLOv8 model for e-waste sorting.
    
    Tasks:
    1. Object detection (classification + localization)
    2. Economic value estimation
    3. Hazard level assessment
    """
    
    def __init__(
        self,
        config: Optional[SortingConfig] = None,
        pretrained: bool = True,
        freeze_backbone: bool = False
    ):
        super().__init__()
        
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError("Ultralytics package required for YOLOv8")
        
        self.config = config or get_config().sorting
        self.logger = get_logger("MultiTaskYOLO")
        
        # Load base YOLO model
        model_name = f"{self.config.model_size}.pt" if pretrained else f"{self.config.model_size}.yaml"
        self.yolo = YOLO(model_name)
        
        # Get backbone feature dimensions
        self.feature_dim = self._get_feature_dim()
        
        # Initialize additional heads
        self.value_head = ValueHead(
            in_features=self.feature_dim,
            hidden_dim=self.config.value_head_hidden,
            num_classes=self.config.num_classes
        )
        
        self.hazard_head = HazardHead(
            in_features=self.feature_dim,
            hidden_dim=self.config.hazard_head_hidden,
            num_classes=self.config.num_classes
        )
        
        # Feature extraction hook
        self._features = None
        self._register_hooks()
        
        # Freeze backbone if specified
        if freeze_backbone:
            self._freeze_backbone()
        
        # Loss weights
        self.loss_weights = {
            "detection": self.config.detection_loss_weight,
            "value": self.config.value_loss_weight,
            "hazard": self.config.hazard_loss_weight
        }
        
        self.logger.info(f"MultiTaskYOLO initialized with {self.config.model_size}")
    
    def _get_feature_dim(self) -> int:
        """Get backbone output feature dimensions."""
        dims = {
            "yolov8n": 256,
            "yolov8s": 512,
            "yolov8m": 768,
            "yolov8l": 1024,
            "yolov8x": 1280
        }
        return dims.get(self.config.model_size, 768)
    
    def _register_hooks(self) -> None:
        """Register forward hooks to extract backbone features."""
        # Hook into the last layer before detection head
        def hook_fn(module, input, output):
            self._features = output
        
        # Find the appropriate layer in YOLO model
        # Typically this is the SPPF or the last C2f block
        model = self.yolo.model
        
        # Register hook on backbone output
        for name, module in model.model.named_modules():
            if isinstance(module, (type(None),)) or name == "":
                continue
            # Look for the last feature extraction layer
            if "9" in name or "sppf" in name.lower():  # Layer 9 in YOLO is typically SPPF
                module.register_forward_hook(hook_fn)
                self.logger.debug(f"Hook registered on layer: {name}")
                break
    
    def _freeze_backbone(self) -> None:
        """Freeze backbone weights."""
        for param in self.yolo.model.parameters():
            param.requires_grad = False
        self.logger.info("Backbone frozen")
    
    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone weights."""
        for param in self.yolo.model.parameters():
            param.requires_grad = True
        self.logger.info("Backbone unfrozen")
    
    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract backbone features from images.
        
        Args:
            images: Input images [B, 3, H, W]
        
        Returns:
            Features [B, C, H', W']
        """
        # Run forward pass to trigger hooks
        with torch.no_grad():
            _ = self.yolo.model(images)
        
        return self._features
    
    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[Dict[str, torch.Tensor]] = None,
        return_features: bool = False
    ) -> Dict[str, Any]:
        """
        Forward pass for multi-task prediction.
        
        Args:
            images: Input images [B, 3, H, W]
            targets: Optional targets for training
            return_features: Whether to return backbone features
        
        Returns:
            Dict with detection_results, value_pred, hazard_outputs, losses (if training)
        """
        outputs = {}
        
        # Detection forward pass
        if self.training and targets is not None:
            det_loss = self.yolo.model.loss(images, targets.get("detection_targets", []))
            outputs["detection_loss"] = det_loss
        else:
            det_results = self.yolo.model(images)
            outputs["detection_results"] = det_results
        
        # Get backbone features
        features = self._features
        if features is None:
            # Fallback: extract features explicitly
            features = self.extract_features(images)
        
        if return_features:
            outputs["features"] = features
        
        # Get class predictions from detection
        if "detection_results" in outputs:
            # Extract class IDs from detection results
            class_ids = self._extract_class_ids(outputs["detection_results"])
        else:
            class_ids = targets.get("class_ids") if targets else None
        
        # Value prediction
        value_pred, value_uncertainty = self.value_head(
            features, class_ids, return_uncertainty=True
        )
        outputs["value_pred"] = value_pred
        outputs["value_uncertainty"] = value_uncertainty
        
        # Hazard prediction
        hazard_outputs = self.hazard_head(features, class_ids)
        outputs["hazard_score"] = hazard_outputs["hazard_score"]
        outputs["hazard_components"] = torch.sigmoid(hazard_outputs["component_logits"])
        outputs["disposal_logits"] = hazard_outputs["disposal_logits"]
        
        # Compute losses during training
        if self.training and targets is not None:
            outputs["losses"] = self._compute_losses(outputs, targets)
        
        return outputs
    
    def _extract_class_ids(self, detection_results) -> Optional[torch.Tensor]:
        """Extract class IDs from detection results."""
        try:
            if hasattr(detection_results, 'boxes') and len(detection_results.boxes) > 0:
                return detection_results.boxes.cls.long()
        except:
            pass
        return None
    
    def _compute_losses(
        self,
        outputs: Dict[str, Any],
        targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Compute multi-task losses."""
        losses = {}
        
        # Value loss
        if "value_targets" in targets:
            value_loss = self.value_head.compute_loss(
                outputs["value_pred"],
                targets["value_targets"],
                outputs.get("value_uncertainty")
            )
            losses["value_loss"] = value_loss * self.loss_weights["value"]
        
        # Hazard loss
        if "hazard_targets" in targets:
            hazard_outputs = {
                "hazard_score": outputs["hazard_score"],
                "component_logits": outputs.get("component_logits", 
                    torch.zeros_like(outputs["hazard_components"])),
                "disposal_logits": outputs["disposal_logits"]
            }
            hazard_loss, _ = self.hazard_head.compute_loss(
                hazard_outputs,
                targets["hazard_targets"]
            )
            losses["hazard_loss"] = hazard_loss * self.loss_weights["hazard"]
        
        # Detection loss (already computed in forward)
        if "detection_loss" in outputs:
            losses["detection_loss"] = outputs["detection_loss"] * self.loss_weights["detection"]
        
        # Total loss
        losses["total_loss"] = sum(losses.values())
        
        return losses
    
    def predict(
        self,
        images: torch.Tensor,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45
    ) -> List[Dict[str, Any]]:
        """
        Run inference with all heads.
        
        Returns:
            List of prediction dicts per image
        """
        self.eval()
        
        with torch.no_grad():
            outputs = self.forward(images, return_features=True)
        
        predictions = []
        batch_size = images.size(0)
        
        for i in range(batch_size):
            pred = {
                "value_estimate": outputs["value_pred"][i].item(),
                "value_uncertainty": outputs["value_uncertainty"][i].item(),
                "hazard_score": outputs["hazard_score"][i].item(),
                "hazard_components": outputs["hazard_components"][i].cpu().numpy(),
                "disposal_recommendation": outputs["disposal_logits"][i].argmax().item()
            }
            
            # Add detection results if available
            if "detection_results" in outputs:
                det = outputs["detection_results"][i] if hasattr(outputs["detection_results"], '__getitem__') else outputs["detection_results"]
                if hasattr(det, 'boxes'):
                    pred["boxes"] = det.boxes.xyxy.cpu().numpy()
                    pred["scores"] = det.boxes.conf.cpu().numpy()
                    pred["class_ids"] = det.boxes.cls.cpu().numpy().astype(int)
            
            predictions.append(pred)
        
        return predictions
    
    def train_step(
        self,
        images: torch.Tensor,
        targets: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer
    ) -> Dict[str, float]:
        """
        Single training step.
        
        Returns:
            Dictionary of loss values
        """
        self.train()
        
        optimizer.zero_grad()
        
        outputs = self.forward(images, targets)
        losses = outputs["losses"]
        
        losses["total_loss"].backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=10.0)
        
        optimizer.step()
        
        return {k: v.item() for k, v in losses.items()}
    
    def save(self, path: str) -> None:
        """Save model weights."""
        torch.save({
            "value_head": self.value_head.state_dict(),
            "hazard_head": self.hazard_head.state_dict(),
            "config": self.config,
            "loss_weights": self.loss_weights
        }, path)
        
        # Save YOLO separately
        yolo_path = str(Path(path).with_suffix('.pt'))
        # Note: YOLO has its own save mechanism
        self.logger.info(f"Multi-task heads saved to {path}")
    
    def load(self, path: str) -> None:
        """Load model weights."""
        checkpoint = torch.load(path, map_location='cpu')
        
        self.value_head.load_state_dict(checkpoint["value_head"])
        self.hazard_head.load_state_dict(checkpoint["hazard_head"])
        self.loss_weights = checkpoint.get("loss_weights", self.loss_weights)
        
        self.logger.info(f"Multi-task heads loaded from {path}")


class MultiTaskYOLOTrainer:
    """
    Trainer for multi-task YOLO model.
    Handles joint training of detection, value, and hazard tasks.
    """
    
    def __init__(
        self,
        model: MultiTaskYOLO,
        learning_rate: float = 1e-3,
        weight_decay: float = 5e-4,
        device: str = "cuda"
    ):
        self.model = model.to(device)
        self.device = device
        self.logger = get_logger("MultiTaskYOLOTrainer")
        
        # Separate optimizers for different components
        self.optimizer = torch.optim.AdamW([
            {"params": model.value_head.parameters(), "lr": learning_rate},
            {"params": model.hazard_head.parameters(), "lr": learning_rate},
        ], weight_decay=weight_decay)
        
        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=100, eta_min=1e-6
        )
        
        # Training history
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "value_mae": [],
            "hazard_accuracy": []
        }
    
    def _move_targets_to_device(self, targets: Dict) -> Dict:
        """Recursively move targets to device, handling nested dicts."""
        result = {}
        for k, v in targets.items():
            if isinstance(v, torch.Tensor):
                result[k] = v.to(self.device)
            elif isinstance(v, dict):
                result[k] = self._move_targets_to_device(v)
            else:
                result[k] = v
        return result
    
    def train_epoch(
        self,
        train_loader,
        epoch: int
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        epoch_losses = {
            "total_loss": 0.0,
            "value_loss": 0.0,
            "hazard_loss": 0.0,
            "detection_loss": 0.0
        }
        
        num_batches = 0
        
        for batch in train_loader:
            images = batch["images"].to(self.device)
            # Handle nested target dicts properly
            targets = self._move_targets_to_device(batch["targets"])
            
            losses = self.model.train_step(images, targets, self.optimizer)
            
            for k, v in losses.items():
                if k in epoch_losses:
                    epoch_losses[k] += v
            
            num_batches += 1
        
        # Average losses
        epoch_losses = {k: v / max(1, num_batches) for k, v in epoch_losses.items()}
        
        # Step scheduler
        self.scheduler.step()
        
        self.history["train_loss"].append(epoch_losses["total_loss"])
        
        return epoch_losses
    
    def validate(
        self,
        val_loader
    ) -> Dict[str, float]:
        """Validate model."""
        self.model.eval()
        
        total_loss = 0.0
        value_errors = []
        hazard_correct = 0
        hazard_total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch["images"].to(self.device)
                targets = {k: v.to(self.device) for k, v in batch["targets"].items()}
                
                outputs = self.model(images, targets)
                
                if "losses" in outputs:
                    total_loss += outputs["losses"]["total_loss"].item()
                
                # Value MAE
                if "value_targets" in targets:
                    value_errors.extend(
                        (outputs["value_pred"] - targets["value_targets"]).abs().cpu().tolist()
                    )
                
                # Hazard accuracy
                if "hazard_targets" in targets and "hazard_score" in targets["hazard_targets"]:
                    pred_high = outputs["hazard_score"] > 0.5
                    target_high = targets["hazard_targets"]["hazard_score"] > 0.5
                    hazard_correct += (pred_high == target_high).sum().item()
                    hazard_total += len(pred_high)
        
        metrics = {
            "val_loss": total_loss / max(1, len(val_loader)),
            "value_mae": np.mean(value_errors) if value_errors else 0.0,
            "hazard_accuracy": hazard_correct / max(1, hazard_total)
        }
        
        self.history["val_loss"].append(metrics["val_loss"])
        self.history["value_mae"].append(metrics["value_mae"])
        self.history["hazard_accuracy"].append(metrics["hazard_accuracy"])
        
        return metrics


def create_multitask_yolo(
    config: Optional[SortingConfig] = None,
    pretrained: bool = True
) -> MultiTaskYOLO:
    """Factory function to create multi-task YOLO."""
    return MultiTaskYOLO(config, pretrained)
