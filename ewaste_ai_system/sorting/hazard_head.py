"""
Hazard Head module for E-Waste AI System.
Classification/regression head for hazard level estimation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List

from utils.config import get_config, SortingConfig
from utils.logger import get_logger


class HazardCategory:
    """Hazard categories and their properties."""
    
    # Hazard components present in different e-waste types
    HAZARD_COMPONENTS = {
        "lead": {"level": 0.8, "classes": ["monitor", "pcb", "battery"]},
        "mercury": {"level": 0.9, "classes": ["monitor", "battery"]},
        "cadmium": {"level": 0.85, "classes": ["battery", "pcb"]},
        "lithium": {"level": 0.7, "classes": ["smartphone", "laptop", "tablet", "battery"]},
        "brominated_flame_retardants": {"level": 0.6, "classes": ["pcb", "laptop", "printer"]},
        "pvc": {"level": 0.4, "classes": ["cable", "keyboard", "mouse"]},
    }
    
    @classmethod
    def get_hazard_labels(cls, class_name: str) -> List[str]:
        """Get hazard component labels for a class."""
        labels = []
        for component, info in cls.HAZARD_COMPONENTS.items():
            if class_name in info["classes"]:
                labels.append(component)
        return labels
    
    @classmethod
    def get_base_hazard(cls, class_name: str) -> float:
        """Get base hazard level for a class."""
        total_hazard = 0.0
        count = 0
        
        for component, info in cls.HAZARD_COMPONENTS.items():
            if class_name in info["classes"]:
                total_hazard += info["level"]
                count += 1
        
        return total_hazard / max(1, count)


class HazardHead(nn.Module):
    """
    Hazard estimation head predicting hazard scores and component presence.
    Multi-task: overall hazard regression + component classification.
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 128,
        num_classes: int = 15,
        num_hazard_components: int = 6,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.num_hazard_components = num_hazard_components
        
        # Feature processor
        self.feature_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Class embedding for hazard context
        self.class_embedding = nn.Embedding(num_classes, hidden_dim // 2)
        
        # Shared representation
        self.shared_layers = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Hazard score regression (0-1)
        self.hazard_regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()  # Output in [0, 1]
        )
        
        # Hazard component classification (multi-label)
        self.component_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_hazard_components)
            # No sigmoid - will use BCEWithLogitsLoss
        )
        
        # Disposal recommendation (4 classes: recycle, special_handling, certified_disposal, safe_disposal)
        self.disposal_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 4)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(
        self,
        features: torch.Tensor,
        class_ids: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            features: Backbone features [B, C, H, W] or [B, C]
            class_ids: Predicted class indices [B] (optional)
        
        Returns:
            Dict with hazard_score, component_logits, disposal_logits
        """
        # Process features
        if features.dim() == 4:
            x = self.feature_proj(features)
        else:
            x = features
            if features.dim() == 2:
                x = self.feature_proj[3:](x)  # Apply linear + relu + dropout
        
        # Add class context
        if class_ids is not None:
            class_emb = self.class_embedding(class_ids)
        else:
            batch_size = x.size(0)
            class_emb = torch.zeros(batch_size, self.class_embedding.embedding_dim).to(x.device)
        
        x = torch.cat([x, class_emb], dim=-1)
        
        # Shared representation
        shared = self.shared_layers(x)
        
        # Predictions
        hazard_score = self.hazard_regressor(shared)
        component_logits = self.component_classifier(shared)
        disposal_logits = self.disposal_classifier(shared)
        
        return {
            "hazard_score": hazard_score,
            "component_logits": component_logits,
            "disposal_logits": disposal_logits
        }
    
    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        weights: Optional[Dict[str, float]] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute multi-task loss.
        
        Args:
            outputs: Model outputs dict
            targets: Ground truth dict with hazard_score, component_labels, disposal_labels
            weights: Optional loss weights per task
        
        Returns:
            total_loss, loss_dict
        """
        weights = weights or {
            "hazard": 1.0,
            "component": 0.5,
            "disposal": 0.3
        }
        
        loss_dict = {}
        
        # Hazard score loss (MSE)
        if "hazard_score" in targets:
            hazard_loss = F.mse_loss(
                outputs["hazard_score"],
                targets["hazard_score"]
            )
            loss_dict["hazard_loss"] = hazard_loss
        
        # Component classification loss (BCE)
        if "component_labels" in targets:
            component_loss = F.binary_cross_entropy_with_logits(
                outputs["component_logits"],
                targets["component_labels"]
            )
            loss_dict["component_loss"] = component_loss
        
        # Disposal classification loss (CE)
        if "disposal_labels" in targets:
            disposal_loss = F.cross_entropy(
                outputs["disposal_logits"],
                targets["disposal_labels"]
            )
            loss_dict["disposal_loss"] = disposal_loss
        
        # Weighted total
        total_loss = sum(
            weights.get(k.replace("_loss", ""), 1.0) * v 
            for k, v in loss_dict.items()
        )
        
        return total_loss, loss_dict
    
    def predict(
        self,
        features: torch.Tensor,
        class_ids: Optional[torch.Tensor] = None,
        threshold: float = 0.5
    ) -> Dict[str, torch.Tensor]:
        """
        Get predictions with thresholding.
        
        Returns:
            hazard_score: [B, 1]
            component_probs: [B, num_components]
            disposal_class: [B]
        """
        with torch.no_grad():
            outputs = self.forward(features, class_ids)
            
            return {
                "hazard_score": outputs["hazard_score"],
                "component_probs": torch.sigmoid(outputs["component_logits"]),
                "component_present": (torch.sigmoid(outputs["component_logits"]) > threshold).float(),
                "disposal_class": outputs["disposal_logits"].argmax(dim=-1)
            }


class HazardHeadWithRiskAssessment(HazardHead):
    """
    Extended hazard head with risk assessment scoring.
    Combines hazard level with handling difficulty and disposal cost factors.
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 128,
        num_classes: int = 15,
        num_hazard_components: int = 6
    ):
        super().__init__(in_features, hidden_dim, num_classes, num_hazard_components)
        
        # Additional risk factors
        self.handling_difficulty = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()
        )
        
        self.disposal_cost_factor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()
        )
    
    def forward(
        self,
        features: torch.Tensor,
        class_ids: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Forward with additional risk factors."""
        base_outputs = super().forward(features, class_ids)
        
        # Get shared representation for risk factors
        if features.dim() == 4:
            x = self.feature_proj(features)
        else:
            x = features
        
        if class_ids is not None:
            class_emb = self.class_embedding(class_ids)
        else:
            class_emb = torch.zeros(x.size(0), self.class_embedding.embedding_dim).to(x.device)
        
        x = torch.cat([x, class_emb], dim=-1)
        shared = self.shared_layers(x)
        
        # Additional risk outputs
        base_outputs["handling_difficulty"] = self.handling_difficulty(shared)
        base_outputs["disposal_cost_factor"] = self.disposal_cost_factor(shared)
        
        # Composite risk score
        hazard = base_outputs["hazard_score"]
        handling = base_outputs["handling_difficulty"]
        cost = base_outputs["disposal_cost_factor"]
        
        base_outputs["risk_score"] = 0.5 * hazard + 0.3 * handling + 0.2 * cost
        
        return base_outputs
    
    def get_risk_report(
        self,
        features: torch.Tensor,
        class_ids: torch.Tensor,
        class_names: List[str]
    ) -> List[Dict]:
        """
        Generate human-readable risk reports.
        
        Returns:
            List of risk report dictionaries
        """
        reports = []
        
        predictions = self.predict(features, class_ids)
        outputs = self.forward(features, class_ids)
        
        component_names = list(HazardCategory.HAZARD_COMPONENTS.keys())
        disposal_names = ["recycle", "special_handling", "certified_disposal", "safe_disposal"]
        
        batch_size = features.size(0)
        
        for i in range(batch_size):
            class_id = class_ids[i].item()
            class_name = class_names[class_id] if class_id < len(class_names) else "unknown"
            
            # Get component presence
            components = []
            for j, comp_name in enumerate(component_names):
                if predictions["component_present"][i, j].item() > 0.5:
                    components.append(comp_name)
            
            report = {
                "class": class_name,
                "hazard_score": outputs["hazard_score"][i].item(),
                "risk_score": outputs["risk_score"][i].item(),
                "handling_difficulty": outputs["handling_difficulty"][i].item(),
                "disposal_cost_factor": outputs["disposal_cost_factor"][i].item(),
                "hazardous_components": components,
                "recommended_disposal": disposal_names[predictions["disposal_class"][i].item()],
                "priority_level": "high" if outputs["risk_score"][i].item() > 0.7 else 
                                  "medium" if outputs["risk_score"][i].item() > 0.4 else "low"
            }
            
            reports.append(report)
        
        return reports


def create_hazard_head(config: Optional[SortingConfig] = None) -> HazardHead:
    """Factory function to create hazard head."""
    config = config or get_config().sorting
    
    backbone_dims = {
        "yolov8n": 256,
        "yolov8s": 512,
        "yolov8m": 768,
        "yolov8l": 1024,
        "yolov8x": 1280
    }
    
    in_features = backbone_dims.get(config.model_size, 768)
    
    return HazardHead(
        in_features=in_features,
        hidden_dim=config.hazard_head_hidden,
        num_classes=config.num_classes,
        num_hazard_components=6
    )
