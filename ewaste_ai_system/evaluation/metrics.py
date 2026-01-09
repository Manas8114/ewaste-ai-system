"""
Metrics module for E-Waste AI System.
Comprehensive evaluation metrics for routing and sorting.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict

from utils.config import get_config
from utils.logger import get_logger


@dataclass
class RoutingMetrics:
    """Metrics for routing evaluation."""
    total_distance_km: float = 0.0
    total_time_hours: float = 0.0
    total_emissions_kg: float = 0.0
    total_fuel_liters: float = 0.0
    bins_collected: int = 0
    overflow_events: int = 0
    value_recovered_usd: float = 0.0
    hazard_collected_score: float = 0.0
    vehicle_utilization: float = 0.0
    
    # Derived metrics
    distance_per_bin: float = 0.0
    emissions_per_bin: float = 0.0
    value_per_km: float = 0.0
    
    def compute_derived(self) -> None:
        """Compute derived metrics."""
        if self.bins_collected > 0:
            self.distance_per_bin = self.total_distance_km / self.bins_collected
            self.emissions_per_bin = self.total_emissions_kg / self.bins_collected
        
        if self.total_distance_km > 0:
            self.value_per_km = self.value_recovered_usd / self.total_distance_km
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "total_distance_km": self.total_distance_km,
            "total_time_hours": self.total_time_hours,
            "total_emissions_kg": self.total_emissions_kg,
            "total_fuel_liters": self.total_fuel_liters,
            "bins_collected": self.bins_collected,
            "overflow_events": self.overflow_events,
            "value_recovered_usd": self.value_recovered_usd,
            "hazard_collected_score": self.hazard_collected_score,
            "vehicle_utilization": self.vehicle_utilization,
            "distance_per_bin": self.distance_per_bin,
            "emissions_per_bin": self.emissions_per_bin,
            "value_per_km": self.value_per_km
        }


@dataclass
class SortingMetrics:
    """Metrics for sorting evaluation."""
    # Detection metrics
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    mAP_50: float = 0.0
    mAP_50_95: float = 0.0
    
    # Value estimation metrics
    value_mae: float = 0.0
    value_rmse: float = 0.0
    value_mape: float = 0.0
    value_r2: float = 0.0
    
    # Hazard estimation metrics
    hazard_accuracy: float = 0.0
    hazard_auc: float = 0.0
    component_precision: float = 0.0
    component_recall: float = 0.0
    
    # Per-class metrics
    per_class_ap: Dict[str, float] = field(default_factory=dict)
    per_class_value_mae: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "mAP_50": self.mAP_50,
            "mAP_50_95": self.mAP_50_95,
            "value_mae": self.value_mae,
            "value_rmse": self.value_rmse,
            "value_mape": self.value_mape,
            "value_r2": self.value_r2,
            "hazard_accuracy": self.hazard_accuracy,
            "hazard_auc": self.hazard_auc,
            "component_precision": self.component_precision,
            "component_recall": self.component_recall,
            "per_class_ap": self.per_class_ap,
            "per_class_value_mae": self.per_class_value_mae
        }


class MetricsCalculator:
    """
    Calculator for all evaluation metrics.
    """
    
    def __init__(self):
        self.logger = get_logger("MetricsCalculator")
    
    # ==================== Routing Metrics ====================
    
    def compute_routing_metrics(
        self,
        episode_data: Dict[str, Any]
    ) -> RoutingMetrics:
        """
        Compute routing metrics from episode data.
        
        Args:
            episode_data: Dict containing episode statistics
        
        Returns:
            RoutingMetrics object
        """
        metrics = RoutingMetrics(
            total_distance_km=episode_data.get("total_distance_km", 0),
            total_time_hours=episode_data.get("total_time_hours", 0),
            total_emissions_kg=episode_data.get("total_emissions_kg", 0),
            total_fuel_liters=episode_data.get("total_fuel_liters", 0),
            bins_collected=episode_data.get("bins_collected", 0),
            overflow_events=episode_data.get("overflow_events", 0),
            value_recovered_usd=episode_data.get("value_recovered_usd", 0),
            hazard_collected_score=episode_data.get("hazard_collected_score", 0),
            vehicle_utilization=episode_data.get("vehicle_utilization", 0)
        )
        
        metrics.compute_derived()
        
        return metrics
    
    def compute_pareto_metrics(
        self,
        episodes: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Compute Pareto-related metrics across episodes.
        """
        if not episodes:
            return {}
        
        # Extract objective values
        objectives = {
            "distance": [],
            "emissions": [],
            "value": [],
            "hazard": []
        }
        
        for ep in episodes:
            objectives["distance"].append(ep.get("total_distance_km", 0))
            objectives["emissions"].append(ep.get("total_emissions_kg", 0))
            objectives["value"].append(ep.get("value_recovered_usd", 0))
            objectives["hazard"].append(ep.get("hazard_collected_score", 0))
        
        # Find Pareto front (simplified 2D)
        pareto_indices = self._find_pareto_front_2d(
            np.array(objectives["distance"]),
            np.array(objectives["value"])
        )
        
        return {
            "num_episodes": len(episodes),
            "pareto_front_size": len(pareto_indices),
            "pareto_indices": pareto_indices.tolist(),
            "objective_ranges": {
                k: {"min": float(np.min(v)), "max": float(np.max(v)), "mean": float(np.mean(v))}
                for k, v in objectives.items() if v
            }
        }
    
    def _find_pareto_front_2d(
        self,
        obj1: np.ndarray,
        obj2: np.ndarray
    ) -> np.ndarray:
        """Find Pareto front for 2 objectives (minimize obj1, maximize obj2)."""
        n = len(obj1)
        is_pareto = np.ones(n, dtype=bool)
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    # j dominates i if j is better in obj1 and obj2
                    if obj1[j] <= obj1[i] and obj2[j] >= obj2[i]:
                        if obj1[j] < obj1[i] or obj2[j] > obj2[i]:
                            is_pareto[i] = False
                            break
        
        return np.where(is_pareto)[0]
    
    # ==================== Sorting Metrics ====================
    
    def compute_detection_metrics(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict],
        iou_threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Compute object detection metrics.
        """
        total_tp = 0
        total_fp = 0
        total_fn = 0
        
        for pred, gt in zip(predictions, ground_truth):
            pred_boxes = pred.get("boxes", [])
            pred_classes = pred.get("class_ids", [])
            gt_boxes = gt.get("boxes", [])
            gt_classes = gt.get("class_ids", [])
            
            matched_gt = set()
            
            for i, (p_box, p_cls) in enumerate(zip(pred_boxes, pred_classes)):
                best_iou = 0
                best_j = -1
                
                for j, (g_box, g_cls) in enumerate(zip(gt_boxes, gt_classes)):
                    if j in matched_gt or p_cls != g_cls:
                        continue
                    
                    iou = self._compute_iou(p_box, g_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j
                
                if best_iou >= iou_threshold:
                    total_tp += 1
                    matched_gt.add(best_j)
                else:
                    total_fp += 1
            
            total_fn += len(gt_boxes) - len(matched_gt)
        
        precision = total_tp / max(1, total_tp + total_fp)
        recall = total_tp / max(1, total_tp + total_fn)
        f1 = 2 * precision * recall / max(1e-6, precision + recall)
        
        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "true_positives": total_tp,
            "false_positives": total_fp,
            "false_negatives": total_fn
        }
    
    def _compute_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """Compute IoU between two boxes [x1, y1, x2, y2]."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        union = area1 + area2 - intersection
        
        return intersection / max(1e-6, union)
    
    def compute_value_metrics(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute value estimation metrics.
        """
        predictions = np.asarray(predictions).flatten()
        ground_truth = np.asarray(ground_truth).flatten()
        
        # MAE
        mae = np.mean(np.abs(predictions - ground_truth))
        
        # RMSE
        rmse = np.sqrt(np.mean((predictions - ground_truth) ** 2))
        
        # MAPE
        mape = np.mean(np.abs((predictions - ground_truth) / (ground_truth + 1e-6))) * 100
        
        # R²
        ss_res = np.sum((predictions - ground_truth) ** 2)
        ss_tot = np.sum((ground_truth - np.mean(ground_truth)) ** 2)
        r2 = 1 - (ss_res / max(1e-6, ss_tot))
        
        return {
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
            "r2": float(r2)
        }
    
    def compute_hazard_metrics(
        self,
        pred_scores: np.ndarray,
        true_scores: np.ndarray,
        pred_components: Optional[np.ndarray] = None,
        true_components: Optional[np.ndarray] = None,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Compute hazard estimation metrics.
        """
        pred_scores = np.asarray(pred_scores).flatten()
        true_scores = np.asarray(true_scores).flatten()
        
        # Binary accuracy (high/low hazard)
        pred_high = pred_scores > threshold
        true_high = true_scores > threshold
        accuracy = np.mean(pred_high == true_high)
        
        # AUC approximation
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(true_high.astype(int), pred_scores)
        except:
            auc = 0.5
        
        metrics = {
            "accuracy": float(accuracy),
            "auc": float(auc),
            "score_mae": float(np.mean(np.abs(pred_scores - true_scores)))
        }
        
        # Component-level metrics
        if pred_components is not None and true_components is not None:
            pred_components = np.asarray(pred_components) > threshold
            true_components = np.asarray(true_components)
            
            # Per-sample precision and recall
            tp = np.sum(pred_components & true_components, axis=1)
            fp = np.sum(pred_components & ~true_components, axis=1)
            fn = np.sum(~pred_components & true_components, axis=1)
            
            comp_precision = np.mean(tp / np.maximum(1, tp + fp))
            comp_recall = np.mean(tp / np.maximum(1, tp + fn))
            
            metrics["component_precision"] = float(comp_precision)
            metrics["component_recall"] = float(comp_recall)
        
        return metrics
    
    def compute_sorting_metrics(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict]
    ) -> SortingMetrics:
        """
        Compute all sorting metrics.
        """
        metrics = SortingMetrics()
        
        # Detection metrics
        det_metrics = self.compute_detection_metrics(predictions, ground_truth)
        metrics.precision = det_metrics["precision"]
        metrics.recall = det_metrics["recall"]
        metrics.f1_score = det_metrics["f1_score"]
        
        # Value metrics
        pred_values = [p.get("value_estimate", 0) for p in predictions]
        true_values = [g.get("value", 0) for g in ground_truth]
        
        if pred_values and true_values:
            value_metrics = self.compute_value_metrics(pred_values, true_values)
            metrics.value_mae = value_metrics["mae"]
            metrics.value_rmse = value_metrics["rmse"]
            metrics.value_mape = value_metrics["mape"]
            metrics.value_r2 = value_metrics["r2"]
        
        # Hazard metrics
        pred_hazard = [p.get("hazard_score", 0) for p in predictions]
        true_hazard = [g.get("hazard_score", 0) for g in ground_truth]
        
        if pred_hazard and true_hazard:
            hazard_metrics = self.compute_hazard_metrics(pred_hazard, true_hazard)
            metrics.hazard_accuracy = hazard_metrics["accuracy"]
            metrics.hazard_auc = hazard_metrics["auc"]
        
        return metrics
    
    # ==================== Comparison Metrics ====================
    
    def compare_baselines(
        self,
        results: Dict[str, Dict[str, float]],
        baseline_name: str = "baseline"
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare results against baseline.
        
        Args:
            results: Dict mapping method name to metrics dict
            baseline_name: Name of baseline method
        
        Returns:
            Relative improvements over baseline
        """
        if baseline_name not in results:
            self.logger.warning(f"Baseline '{baseline_name}' not found")
            return {}
        
        baseline = results[baseline_name]
        comparisons = {}
        
        for method, metrics in results.items():
            if method == baseline_name:
                continue
            
            method_comparison = {}
            for metric_name, value in metrics.items():
                baseline_value = baseline.get(metric_name, 0)
                
                if baseline_value != 0:
                    # Relative improvement
                    improvement = ((value - baseline_value) / abs(baseline_value)) * 100
                    method_comparison[metric_name] = {
                        "value": value,
                        "baseline": baseline_value,
                        "improvement_pct": improvement
                    }
            
            comparisons[method] = method_comparison
        
        return comparisons


def create_metrics_calculator() -> MetricsCalculator:
    """Factory function to create metrics calculator."""
    return MetricsCalculator()
