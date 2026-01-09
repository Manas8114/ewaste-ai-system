"""
Grad-CAM Sorting Explainability module for E-Waste AI System.
Visual explanations for sorting model predictions.
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import json

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    PLT_AVAILABLE = True
except ImportError:
    PLT_AVAILABLE = False

from utils.config import get_config, ExplainabilityConfig
from utils.logger import get_logger


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for CNN explanations.
    Generates visual heatmaps showing which regions influenced predictions.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: Optional[str] = None,
        config: Optional[ExplainabilityConfig] = None
    ):
        self.config = config or get_config().explainability
        self.logger = get_logger("GradCAM")
        
        self.model = model
        self.model.eval()
        
        # Storage for activations and gradients
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        
        # Find and register hooks on target layer
        self.target_layer = target_layer or self.config.gradcam_target_layer
        self._register_hooks()
    
    def _register_hooks(self) -> None:
        """Register forward and backward hooks on target layer."""
        
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Find target layer
        target_module = None
        
        for name, module in self.model.named_modules():
            if name == self.target_layer or self.target_layer in name:
                target_module = module
                break
        
        if target_module is None:
            # Fallback: find last conv layer
            for name, module in self.model.named_modules():
                if isinstance(module, torch.nn.Conv2d):
                    target_module = module
                    self.target_layer = name
        
        if target_module is not None:
            target_module.register_forward_hook(forward_hook)
            target_module.register_full_backward_hook(backward_hook)
            self.logger.info(f"Hooks registered on layer: {self.target_layer}")
        else:
            self.logger.warning("Could not find target layer for Grad-CAM")
    
    def generate_cam(
        self,
        image: torch.Tensor,
        target_class: Optional[int] = None,
        target_output: str = "classification"
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Generate Grad-CAM heatmap.
        
        Args:
            image: Input image [1, C, H, W]
            target_class: Target class index (None = predicted class)
            target_output: Which output to explain (classification, value, hazard)
        
        Returns:
            (heatmap, info_dict)
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        # Ensure requires_grad for input
        image = image.requires_grad_(True)
        
        # Forward pass
        self.model.zero_grad()
        outputs = self.model(image)
        
        # Get target output
        if isinstance(outputs, dict):
            if target_output == "value":
                output = outputs.get("value_pred", outputs.get("value"))
            elif target_output == "hazard":
                output = outputs.get("hazard_score", outputs.get("hazard"))
            else:
                output = outputs.get("detection_results", outputs.get("logits", list(outputs.values())[0]))
        else:
            output = outputs
        
        # Handle different output types
        if output.dim() > 1 and output.shape[-1] > 1:
            # Classification output
            if target_class is None:
                target_class = output.argmax(dim=-1).item()
            
            score = output[0, target_class]
            predicted_class = target_class
        else:
            # Regression output
            score = output.sum()
            predicted_class = None
        
        # Backward pass
        score.backward(retain_graph=True)
        
        # Check if gradients were captured
        if self.gradients is None or self.activations is None:
            self.logger.warning("Gradients or activations not captured")
            return np.zeros((image.shape[2], image.shape[3])), {"error": "No gradients"}
        
        # Calculate weights (global average pooling of gradients)
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        
        # Weighted combination of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        
        # Apply ReLU
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        # Resize to input size
        cam = F.interpolate(
            cam,
            size=(image.shape[2], image.shape[3]),
            mode='bilinear',
            align_corners=False
        )
        
        heatmap = cam.squeeze().cpu().numpy()
        
        info = {
            "target_class": predicted_class,
            "confidence": float(torch.softmax(output, dim=-1).max()) if output.dim() > 1 else float(score),
            "target_output": target_output
        }
        
        return heatmap, info
    
    def apply_heatmap(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.5,
        colormap: str = "jet"
    ) -> np.ndarray:
        """
        Overlay heatmap on original image.
        
        Args:
            image: Original image [H, W, C] (RGB, 0-255)
            heatmap: Grad-CAM heatmap [H, W]
            alpha: Blend factor
            colormap: Colormap name
        
        Returns:
            Blended image
        """
        if not CV2_AVAILABLE:
            self.logger.warning("OpenCV not available for heatmap overlay")
            return image
        
        # Resize heatmap if needed
        if heatmap.shape[:2] != image.shape[:2]:
            heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Apply colormap
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        
        colormap_dict = {
            "jet": cv2.COLORMAP_JET,
            "hot": cv2.COLORMAP_HOT,
            "viridis": cv2.COLORMAP_VIRIDIS,
            "inferno": cv2.COLORMAP_INFERNO
        }
        
        cv_colormap = colormap_dict.get(colormap, cv2.COLORMAP_JET)
        colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv_colormap)
        colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)
        
        # Blend
        blended = (alpha * colored_heatmap + (1 - alpha) * image).astype(np.uint8)
        
        return blended
    
    def explain_prediction(
        self,
        image: Union[torch.Tensor, np.ndarray],
        class_names: Optional[List[str]] = None,
        target_outputs: List[str] = ["classification", "value", "hazard"]
    ) -> Dict[str, Any]:
        """
        Generate comprehensive prediction explanation.
        
        Returns:
            Dict with heatmaps and explanations for each output
        """
        if isinstance(image, np.ndarray):
            # Convert to tensor
            if image.ndim == 3 and image.shape[-1] == 3:
                image = image.transpose(2, 0, 1)
            image = torch.from_numpy(image).float()
            if image.max() > 1:
                image = image / 255.0
        
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        original_image = (image.squeeze().permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        
        explanations = {
            "original_image": original_image,
            "outputs": {}
        }
        
        for target in target_outputs:
            try:
                heatmap, info = self.generate_cam(image.clone(), target_output=target)
                
                overlay = self.apply_heatmap(
                    original_image.copy(),
                    heatmap,
                    alpha=0.5,
                    colormap=self.config.gradcam_colormap
                )
                
                # Find most important region
                y, x = np.unravel_index(heatmap.argmax(), heatmap.shape)
                
                explanations["outputs"][target] = {
                    "heatmap": heatmap,
                    "overlay": overlay,
                    "info": info,
                    "focus_region": {"x": int(x), "y": int(y)},
                    "max_activation": float(heatmap.max())
                }
                
            except Exception as e:
                self.logger.error(f"Error generating Grad-CAM for {target}: {e}")
                explanations["outputs"][target] = {"error": str(e)}
        
        # Generate summary
        if class_names and "classification" in explanations["outputs"]:
            class_info = explanations["outputs"]["classification"].get("info", {})
            class_idx = class_info.get("target_class")
            if class_idx is not None and class_idx < len(class_names):
                explanations["predicted_class"] = class_names[class_idx]
        
        return explanations
    
    def batch_explain(
        self,
        images: torch.Tensor,
        batch_size: int = 8
    ) -> List[Dict[str, Any]]:
        """
        Generate explanations for a batch of images.
        """
        explanations = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size]
            
            for img in batch:
                exp = self.explain_prediction(img)
                explanations.append(exp)
        
        return explanations
    
    def save_explanation(
        self,
        explanation: Dict[str, Any],
        output_dir: str,
        prefix: str = "explanation"
    ) -> Dict[str, str]:
        """
        Save explanation to files.
        
        Returns:
            Dict mapping output type to file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        saved_paths = {}
        
        # Save original
        if "original_image" in explanation and CV2_AVAILABLE:
            original_path = output_dir / f"{prefix}_original.png"
            cv2.imwrite(str(original_path), cv2.cvtColor(explanation["original_image"], cv2.COLOR_RGB2BGR))
            saved_paths["original"] = str(original_path)
        
        # Save overlays for each output
        for output_name, data in explanation.get("outputs", {}).items():
            if "overlay" in data and CV2_AVAILABLE:
                overlay_path = output_dir / f"{prefix}_{output_name}_overlay.png"
                cv2.imwrite(str(overlay_path), cv2.cvtColor(data["overlay"], cv2.COLOR_RGB2BGR))
                saved_paths[f"{output_name}_overlay"] = str(overlay_path)
            
            if "heatmap" in data:
                heatmap_path = output_dir / f"{prefix}_{output_name}_heatmap.npy"
                np.save(str(heatmap_path), data["heatmap"])
                saved_paths[f"{output_name}_heatmap"] = str(heatmap_path)
        
        # Save metadata
        meta = {
            "predicted_class": explanation.get("predicted_class"),
            "outputs": {
                k: {"info": v.get("info", {}), "max_activation": v.get("max_activation")}
                for k, v in explanation.get("outputs", {}).items()
                if "error" not in v
            }
        }
        
        meta_path = output_dir / f"{prefix}_metadata.json"
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        saved_paths["metadata"] = str(meta_path)
        
        return saved_paths
    
    def create_comparison_figure(
        self,
        explanation: Dict[str, Any],
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = (15, 5)
    ) -> Optional[str]:
        """
        Create side-by-side comparison figure.
        """
        if not PLT_AVAILABLE:
            return None
        
        outputs = explanation.get("outputs", {})
        num_outputs = len(outputs) + 1  # +1 for original
        
        fig, axes = plt.subplots(1, num_outputs, figsize=figsize)
        
        if num_outputs == 1:
            axes = [axes]
        
        # Original image
        axes[0].imshow(explanation["original_image"])
        axes[0].set_title("Original")
        axes[0].axis('off')
        
        # Overlays
        for i, (name, data) in enumerate(outputs.items(), 1):
            if i < len(axes) and "overlay" in data:
                axes[i].imshow(data["overlay"])
                title = name.replace("_", " ").title()
                if "info" in data and "target_class" in data["info"]:
                    title += f"\n(Class: {data['info']['target_class']})"
                axes[i].set_title(title)
                axes[i].axis('off')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.config.export_dpi, bbox_inches='tight')
            plt.close()
            return output_path
        else:
            plt.close()
            return None


class GradCAMPlusPlus(GradCAM):
    """
    Grad-CAM++ variant with improved localization.
    """
    
    def generate_cam(
        self,
        image: torch.Tensor,
        target_class: Optional[int] = None,
        target_output: str = "classification"
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Generate Grad-CAM++ heatmap with improved weighting.
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        image = image.requires_grad_(True)
        
        self.model.zero_grad()
        outputs = self.model(image)
        
        if isinstance(outputs, dict):
            output = outputs.get("logits", list(outputs.values())[0])
        else:
            output = outputs
        
        if output.dim() > 1 and output.shape[-1] > 1:
            if target_class is None:
                target_class = output.argmax(dim=-1).item()
            score = output[0, target_class]
        else:
            score = output.sum()
            target_class = None
        
        score.backward(retain_graph=True)
        
        if self.gradients is None or self.activations is None:
            return np.zeros((image.shape[2], image.shape[3])), {}
        
        # Grad-CAM++ weighting
        gradients = self.gradients
        activations = self.activations
        
        # Second-order gradients approximation
        alpha_num = gradients.pow(2)
        alpha_denom = 2 * gradients.pow(2) + (gradients.pow(3) * activations).sum(dim=[2, 3], keepdim=True)
        alpha = alpha_num / (alpha_denom + 1e-8)
        
        weights = (alpha * F.relu(gradients)).sum(dim=[2, 3], keepdim=True)
        
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        cam = F.interpolate(
            cam,
            size=(image.shape[2], image.shape[3]),
            mode='bilinear',
            align_corners=False
        )
        
        heatmap = cam.squeeze().cpu().numpy()
        
        return heatmap, {"target_class": target_class, "method": "grad-cam++"}


def create_gradcam(
    model: torch.nn.Module,
    variant: str = "gradcam",
    config: Optional[ExplainabilityConfig] = None
) -> GradCAM:
    """Factory function to create Grad-CAM explainer."""
    if variant == "gradcam++":
        return GradCAMPlusPlus(model, config=config)
    return GradCAM(model, config=config)
