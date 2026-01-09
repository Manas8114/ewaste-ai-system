"""
SHAP Routing Explainability module for E-Waste AI System.
SHAP-based explanations for routing decisions.
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import json

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    PLT_AVAILABLE = True
except ImportError:
    PLT_AVAILABLE = False

from utils.config import get_config, ExplainabilityConfig
from utils.logger import get_logger


class RoutingExplainer:
    """
    SHAP-based explainer for routing decisions.
    Explains why certain bins are prioritized for collection.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        config: Optional[ExplainabilityConfig] = None,
        feature_names: Optional[List[str]] = None
    ):
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP package required for routing explanations")
        
        self.config = config or get_config().explainability
        self.logger = get_logger("RoutingExplainer")
        
        self.model = model
        self.model.eval()
        
        # Default feature names for routing state
        self.feature_names = feature_names or [
            "fill_level",
            "hours_since_emptied",
            "estimated_value",
            "hazard_score",
            "is_overflow_risk",
            "latitude",
            "longitude",
            "is_residential",
            "is_commercial",
            "is_industrial",
            "vehicle_load",
            "vehicle_remaining_capacity",
            "hour_of_day",
            "traffic_congestion"
        ]
        
        self.explainer: Optional[shap.Explainer] = None
        self.background_data: Optional[np.ndarray] = None
    
    def _model_predict(self, X: np.ndarray) -> np.ndarray:
        """Wrapper function for SHAP to call model."""
        with torch.no_grad():
            X_tensor = torch.from_numpy(X).float()
            if hasattr(self.model, 'predict'):
                outputs = self.model.predict(X_tensor)
            elif hasattr(self.model, 'forward'):
                outputs = self.model(X_tensor)
            else:
                outputs = self.model(X_tensor)
            
            if isinstance(outputs, dict):
                # Use Q-values or action scores
                outputs = outputs.get('q_values', outputs.get('scores', list(outputs.values())[0]))
            
            if isinstance(outputs, torch.Tensor):
                outputs = outputs.cpu().numpy()
            
            return outputs
    
    def set_background(
        self,
        background_data: np.ndarray,
        num_samples: Optional[int] = None
    ) -> None:
        """
        Set background data for SHAP.
        
        Args:
            background_data: Background samples [N, features]
            num_samples: Number of samples to use (subsamples if specified)
        """
        num_samples = num_samples or self.config.shap_background_samples
        
        if len(background_data) > num_samples:
            indices = np.random.choice(len(background_data), num_samples, replace=False)
            self.background_data = background_data[indices]
        else:
            self.background_data = background_data
        
        self.logger.info(f"Background data set: {self.background_data.shape}")
    
    def build_explainer(self) -> None:
        """Build SHAP explainer."""
        if self.background_data is None:
            raise ValueError("Background data not set. Call set_background() first.")
        
        # Use KernelExplainer for model-agnostic explanations
        self.explainer = shap.KernelExplainer(
            self._model_predict,
            self.background_data
        )
        
        self.logger.info("SHAP explainer built")
    
    def explain_decision(
        self,
        state: np.ndarray,
        action_idx: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Explain a single routing decision.
        
        Args:
            state: Current state features
            action_idx: Action index to explain (None = explain all)
        
        Returns:
            Explanation dictionary
        """
        if self.explainer is None:
            self.build_explainer()
        
        if state.ndim == 1:
            state = state.reshape(1, -1)
        
        # Compute SHAP values
        shap_values = self.explainer.shap_values(state, nsamples=100)
        
        # Handle multi-output
        if isinstance(shap_values, list):
            if action_idx is not None and action_idx < len(shap_values):
                shap_values = shap_values[action_idx]
            else:
                shap_values = np.mean(shap_values, axis=0)
        
        shap_values = shap_values.flatten()
        
        # Get feature importances
        feature_importance = {}
        for i, name in enumerate(self.feature_names[:len(shap_values)]):
            feature_importance[name] = float(shap_values[i])
        
        # Sort by absolute importance
        sorted_features = sorted(
            feature_importance.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )
        
        return {
            "shap_values": shap_values.tolist(),
            "feature_importance": dict(sorted_features),
            "top_features": sorted_features[:self.config.shap_max_display],
            "base_value": float(self.explainer.expected_value) if hasattr(self.explainer, 'expected_value') else 0.0
        }
    
    def explain_bin_priority(
        self,
        bin_features: Dict[str, float],
        context_features: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """
        Explain why a bin has high/low priority.
        
        Args:
            bin_features: Bin-specific features
            context_features: Vehicle/time context features
        
        Returns:
            Human-readable explanation
        """
        # Combine features
        all_features = bin_features.copy()
        if context_features:
            all_features.update(context_features)
        
        # Convert to array
        feature_vector = np.array([
            all_features.get(name, 0.0) 
            for name in self.feature_names
        ]).reshape(1, -1)
        
        # Get explanation
        explanation = self.explain_decision(feature_vector)
        
        # Generate human-readable summary
        top_features = explanation["top_features"]
        
        reasons = []
        for feature_name, shap_value in top_features[:3]:
            direction = "increases" if shap_value > 0 else "decreases"
            feature_value = all_features.get(feature_name, "N/A")
            reasons.append(
                f"- {feature_name}={feature_value:.2f} {direction} priority (impact: {shap_value:.3f})"
            )
        
        return {
            "detailed_explanation": explanation,
            "summary": "\n".join(reasons),
            "top_positive_factors": [
                (name, val) for name, val in top_features if val > 0
            ][:3],
            "top_negative_factors": [
                (name, val) for name, val in top_features if val < 0
            ][:3]
        }
    
    def generate_summary_report(
        self,
        states: np.ndarray,
        actions: List[int],
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate summary report for multiple decisions.
        """
        if self.explainer is None:
            self.build_explainer()
        
        all_shap_values = []
        
        for state in states:
            if state.ndim == 1:
                state = state.reshape(1, -1)
            
            shap_values = self.explainer.shap_values(state, nsamples=50)
            if isinstance(shap_values, list):
                shap_values = np.mean(shap_values, axis=0)
            
            all_shap_values.append(shap_values.flatten())
        
        all_shap_values = np.array(all_shap_values)
        
        # Compute global feature importance
        global_importance = np.abs(all_shap_values).mean(axis=0)
        
        feature_ranking = {}
        for i, name in enumerate(self.feature_names[:len(global_importance)]):
            feature_ranking[name] = float(global_importance[i])
        
        sorted_ranking = sorted(feature_ranking.items(), key=lambda x: x[1], reverse=True)
        
        report = {
            "num_decisions": len(states),
            "global_feature_importance": dict(sorted_ranking),
            "top_features": sorted_ranking[:5],
            "shap_values_mean": all_shap_values.mean(axis=0).tolist(),
            "shap_values_std": all_shap_values.std(axis=0).tolist()
        }
        
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)
            self.logger.info(f"Report saved to {output_path}")
        
        return report
    
    def plot_explanation(
        self,
        state: np.ndarray,
        output_path: Optional[str] = None,
        title: str = "Routing Decision Explanation"
    ) -> Optional[str]:
        """
        Generate visualization of SHAP explanation.
        """
        if not PLT_AVAILABLE:
            self.logger.warning("Matplotlib not available for plotting")
            return None
        
        explanation = self.explain_decision(state)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Bar plot of feature importance
        features = list(explanation["feature_importance"].keys())[:10]
        values = [explanation["feature_importance"][f] for f in features]
        
        colors = ['green' if v > 0 else 'red' for v in values]
        
        y_pos = np.arange(len(features))
        ax.barh(y_pos, values, color=colors, alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features)
        ax.invert_yaxis()
        ax.set_xlabel('SHAP Value (Impact on Priority)')
        ax.set_title(title)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.config.export_dpi, bbox_inches='tight')
            plt.close()
            return output_path
        else:
            plt.close()
            return None
    
    def export_explanation(
        self,
        explanation: Dict[str, Any],
        output_path: str,
        format: str = "json"
    ) -> None:
        """
        Export explanation to file.
        
        Args:
            explanation: Explanation dictionary
            output_path: Output file path
            format: Export format (json, both)
        """
        output_path = Path(output_path)
        
        if format in ["json", "both"]:
            json_path = output_path.with_suffix('.json')
            
            # Convert numpy arrays to lists
            export_data = {}
            for k, v in explanation.items():
                if isinstance(v, np.ndarray):
                    export_data[k] = v.tolist()
                elif isinstance(v, dict):
                    export_data[k] = {
                        kk: vv.tolist() if isinstance(vv, np.ndarray) else vv
                        for kk, vv in v.items()
                    }
                else:
                    export_data[k] = v
            
            with open(json_path, 'w') as f:
                json.dump(export_data, f, indent=2)
        
        if format in ["png", "both"] and "shap_values" in explanation:
            png_path = output_path.with_suffix('.png')
            # Would need state to generate plot
            self.logger.info(f"To generate plot, call plot_explanation with state data")


def create_routing_explainer(
    model: torch.nn.Module,
    config: Optional[ExplainabilityConfig] = None
) -> RoutingExplainer:
    """Factory function to create routing explainer."""
    return RoutingExplainer(model, config)
