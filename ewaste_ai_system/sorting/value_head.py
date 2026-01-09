"""
Value Head module for E-Waste AI System.
Regression head for economic value estimation from image features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict

from utils.config import get_config, SortingConfig
from utils.logger import get_logger


class ValueHead(nn.Module):
    """
    Value estimation head for economic value prediction.
    Takes backbone features and predicts USD/kg value.
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 256,
        num_classes: int = 15,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.num_classes = num_classes
        
        # Feature processor
        self.feature_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Class-aware value prediction
        self.class_embedding = nn.Embedding(num_classes, hidden_dim // 2)
        
        # Value regression layers
        self.value_regressor = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Uncertainty estimation (optional)
        self.uncertainty_head = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus()  # Ensure positive variance
        )
        
        # Initialize weights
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
        class_ids: Optional[torch.Tensor] = None,
        return_uncertainty: bool = False
    ) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass.
        
        Args:
            features: Backbone features [B, C, H, W] or [B, C]
            class_ids: Predicted class indices [B] (optional)
            return_uncertainty: Whether to return uncertainty estimate
        
        Returns:
            value_pred: Predicted values [B, 1]
            uncertainty: Uncertainty estimates [B, 1] (if requested)
        """
        # Process features
        if features.dim() == 4:
            x = self.feature_proj(features)
        else:
            x = features
            x = self.feature_proj[1:](x)  # Skip pooling if already flattened
        
        # Incorporate class information
        if class_ids is not None:
            class_emb = self.class_embedding(class_ids)
            x = torch.cat([x, class_emb], dim=-1)
        else:
            # Use zero embedding if no class info
            batch_size = x.size(0)
            zero_emb = torch.zeros(batch_size, self.class_embedding.embedding_dim).to(x.device)
            x = torch.cat([x, zero_emb], dim=-1)
        
        # Value prediction
        value_pred = self.value_regressor(x)
        value_pred = F.relu(value_pred)  # Values must be positive
        
        if return_uncertainty:
            uncertainty = self.uncertainty_head(x)
            return value_pred, uncertainty
        
        return value_pred
    
    def compute_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        uncertainty: Optional[torch.Tensor] = None,
        reduction: str = "mean"
    ) -> torch.Tensor:
        """
        Compute value prediction loss.
        Uses Huber loss for robustness to outliers.
        
        Args:
            predictions: Predicted values [B, 1]
            targets: Ground truth values [B, 1]
            uncertainty: Predicted uncertainty [B, 1] (optional)
            reduction: Loss reduction method
        
        Returns:
            Loss value
        """
        if uncertainty is not None:
            # Gaussian negative log-likelihood with uncertainty
            precision = 1.0 / (uncertainty + 1e-6)
            loss = 0.5 * (precision * (predictions - targets) ** 2 + torch.log(uncertainty + 1e-6))
        else:
            # Huber loss (smooth L1)
            loss = F.smooth_l1_loss(predictions, targets, reduction='none')
        
        if reduction == "mean":
            return loss.mean()
        elif reduction == "sum":
            return loss.sum()
        return loss


class ValueHeadWithAttention(nn.Module):
    """
    Value head with spatial attention for focusing on valuable regions.
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 256,
        num_classes: int = 15,
        num_heads: int = 4
    ):
        super().__init__()
        
        self.num_classes = num_classes
        
        # Spatial attention
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(in_features, hidden_dim // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim // 4, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Multi-head self-attention for channel features
        self.channel_attention = nn.MultiheadAttention(
            embed_dim=in_features,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )
        
        # Feature aggregation
        self.feature_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Class embedding
        self.class_embedding = nn.Embedding(num_classes, hidden_dim // 2)
        
        # Value regressor
        self.value_regressor = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
            nn.ReLU()
        )
    
    def forward(
        self,
        features: torch.Tensor,
        class_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with attention maps.
        
        Returns:
            value_pred: Predicted values [B, 1]
            attention_map: Spatial attention weights [B, 1, H, W]
        """
        B, C, H, W = features.shape
        
        # Spatial attention
        attn_map = self.spatial_attention(features)  # [B, 1, H, W]
        weighted_features = features * attn_map
        
        # Global average pooling
        pooled = weighted_features.mean(dim=[2, 3])  # [B, C]
        
        # Channel attention via self-attention
        pooled_seq = pooled.unsqueeze(1)  # [B, 1, C]
        attn_out, _ = self.channel_attention(pooled_seq, pooled_seq, pooled_seq)
        attn_out = attn_out.squeeze(1)  # [B, C]
        
        # Project features
        x = self.feature_proj(attn_out)
        
        # Add class embedding
        if class_ids is not None:
            class_emb = self.class_embedding(class_ids)
        else:
            class_emb = torch.zeros(B, self.class_embedding.embedding_dim).to(features.device)
        
        x = torch.cat([x, class_emb], dim=-1)
        
        # Predict value
        value_pred = self.value_regressor(x)
        
        return value_pred, attn_map


def create_value_head(config: Optional[SortingConfig] = None) -> ValueHead:
    """Factory function to create value head."""
    config = config or get_config().sorting
    
    # Backbone feature dimensions for different YOLO sizes
    backbone_dims = {
        "yolov8n": 256,
        "yolov8s": 512,
        "yolov8m": 768,
        "yolov8l": 1024,
        "yolov8x": 1280
    }
    
    in_features = backbone_dims.get(config.model_size, 768)
    
    return ValueHead(
        in_features=in_features,
        hidden_dim=config.value_head_hidden,
        num_classes=config.num_classes,
        dropout=0.3
    )
