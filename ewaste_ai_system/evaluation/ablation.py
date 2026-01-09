"""
Ablation Studies module for E-Waste AI System.
Systematic ablation experiments for component analysis.
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from pathlib import Path
import json
import copy
from datetime import datetime

from evaluation.metrics import MetricsCalculator, RoutingMetrics, SortingMetrics
from utils.config import get_config
from utils.logger import get_logger, MetricsLogger


@dataclass
class AblationConfig:
    """Configuration for an ablation experiment."""
    name: str
    description: str
    components_disabled: List[str]
    parameter_changes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AblationResult:
    """Result from an ablation experiment."""
    config: AblationConfig
    metrics: Dict[str, float]
    baseline_comparison: Dict[str, float]
    training_time_seconds: float
    notes: str = ""
    
    def to_dict(self) -> Dict:
        return {
            "name": self.config.name,
            "description": self.config.description,
            "components_disabled": self.config.components_disabled,
            "parameter_changes": self.config.parameter_changes,
            "metrics": self.metrics,
            "baseline_comparison": self.baseline_comparison,
            "training_time_seconds": self.training_time_seconds,
            "notes": self.notes
        }


class AblationStudy:
    """
    Framework for running ablation studies.
    Systematically disables components to measure their contribution.
    """
    
    def __init__(
        self,
        model_factory: Callable,
        train_fn: Callable,
        eval_fn: Callable,
        output_dir: Optional[str] = None
    ):
        """
        Args:
            model_factory: Function to create model with config
            train_fn: Training function: train_fn(model, config) -> metrics
            eval_fn: Evaluation function: eval_fn(model) -> metrics
            output_dir: Directory for saving results
        """
        self.logger = get_logger("AblationStudy")
        
        self.model_factory = model_factory
        self.train_fn = train_fn
        self.eval_fn = eval_fn
        
        self.output_dir = Path(output_dir) if output_dir else Path("experiments/ablation")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics_calculator = MetricsCalculator()
        self.metrics_logger = MetricsLogger("ablation_study")
        
        # Store results
        self.baseline_result: Optional[AblationResult] = None
        self.ablation_results: List[AblationResult] = []
    
    def define_routing_ablations(self) -> List[AblationConfig]:
        """Define standard ablations for routing system."""
        return [
            AblationConfig(
                name="no_gnn",
                description="Replace GNN encoder with MLP",
                components_disabled=["gnn_encoder"],
                parameter_changes={"gnn_type": "none", "use_mlp": True}
            ),
            AblationConfig(
                name="single_objective",
                description="Single-objective DQN (distance only)",
                components_disabled=["multi_objective"],
                parameter_changes={
                    "num_objectives": 1,
                    "objective_weights": {"distance_cost": 1.0}
                }
            ),
            AblationConfig(
                name="no_value_reward",
                description="Without material value reward",
                components_disabled=["value_reward"],
                parameter_changes={
                    "objective_weights": {
                        "distance_cost": 0.3,
                        "fuel_emissions": 0.3,
                        "overflow_penalty": 0.3,
                        "material_value_reward": 0.0,
                        "hazard_priority": 0.1
                    }
                }
            ),
            AblationConfig(
                name="no_traffic",
                description="Without traffic simulation",
                components_disabled=["traffic_simulator"],
                parameter_changes={"use_static_traffic": True}
            ),
            AblationConfig(
                name="greedy_baseline",
                description="Greedy nearest-neighbor heuristic",
                components_disabled=["rl_agent"],
                parameter_changes={"use_heuristic": True, "heuristic_type": "greedy"}
            ),
            AblationConfig(
                name="reduced_gnn_layers",
                description="GNN with only 1 layer",
                components_disabled=[],
                parameter_changes={"gnn_num_layers": 1}
            )
        ]
    
    def define_sorting_ablations(self) -> List[AblationConfig]:
        """Define standard ablations for sorting system."""
        return [
            AblationConfig(
                name="no_value_head",
                description="Detection only, no value estimation",
                components_disabled=["value_head"],
                parameter_changes={"enable_value_head": False}
            ),
            AblationConfig(
                name="no_hazard_head",
                description="Detection only, no hazard estimation",
                components_disabled=["hazard_head"],
                parameter_changes={"enable_hazard_head": False}
            ),
            AblationConfig(
                name="single_task",
                description="Detection only (no multi-task)",
                components_disabled=["value_head", "hazard_head"],
                parameter_changes={
                    "enable_value_head": False,
                    "enable_hazard_head": False
                }
            ),
            AblationConfig(
                name="smaller_backbone",
                description="YOLOv8-nano backbone",
                components_disabled=[],
                parameter_changes={"model_size": "yolov8n"}
            ),
            AblationConfig(
                name="frozen_backbone",
                description="Frozen pretrained backbone",
                components_disabled=[],
                parameter_changes={"freeze_backbone": True}
            ),
            AblationConfig(
                name="no_class_embedding",
                description="Value/hazard heads without class embedding",
                components_disabled=["class_embedding"],
                parameter_changes={"use_class_embedding": False}
            )
        ]
    
    def define_active_learning_ablations(self) -> List[AblationConfig]:
        """Define ablations for active learning."""
        return [
            AblationConfig(
                name="random_sampling",
                description="Random sampling instead of uncertainty",
                components_disabled=["uncertainty_sampling"],
                parameter_changes={"strategy": "random"}
            ),
            AblationConfig(
                name="margin_sampling",
                description="Margin sampling strategy",
                components_disabled=[],
                parameter_changes={"strategy": "margin"}
            ),
            AblationConfig(
                name="entropy_sampling",
                description="Entropy sampling strategy",
                components_disabled=[],
                parameter_changes={"strategy": "entropy"}
            ),
            AblationConfig(
                name="smaller_batches",
                description="Smaller query batch size",
                components_disabled=[],
                parameter_changes={"query_batch_size": 10}
            ),
            AblationConfig(
                name="no_retraining",
                description="No incremental retraining",
                components_disabled=["retraining_loop"],
                parameter_changes={"retrain_interval": float('inf')}
            )
        ]
    
    def run_baseline(self, config: Dict[str, Any]) -> AblationResult:
        """Run baseline experiment (full model)."""
        self.logger.info("Running baseline experiment")
        
        start_time = datetime.now()
        
        # Create and train model
        model = self.model_factory(config)
        train_metrics = self.train_fn(model, config)
        eval_metrics = self.eval_fn(model)
        
        training_time = (datetime.now() - start_time).total_seconds()
        
        # Combine metrics
        all_metrics = {**train_metrics, **eval_metrics}
        
        baseline_config = AblationConfig(
            name="baseline",
            description="Full model with all components",
            components_disabled=[]
        )
        
        self.baseline_result = AblationResult(
            config=baseline_config,
            metrics=all_metrics,
            baseline_comparison={k: 0.0 for k in all_metrics},  # 0% difference from self
            training_time_seconds=training_time
        )
        
        self.logger.info(f"Baseline completed: {all_metrics}")
        
        return self.baseline_result
    
    def run_ablation(
        self,
        ablation_config: AblationConfig,
        base_config: Dict[str, Any]
    ) -> AblationResult:
        """Run a single ablation experiment."""
        self.logger.info(f"Running ablation: {ablation_config.name}")
        
        # Modify config
        modified_config = copy.deepcopy(base_config)
        for key, value in ablation_config.parameter_changes.items():
            if isinstance(value, dict) and key in modified_config:
                modified_config[key].update(value)
            else:
                modified_config[key] = value
        
        start_time = datetime.now()
        
        try:
            # Create and train model
            model = self.model_factory(modified_config)
            train_metrics = self.train_fn(model, modified_config)
            eval_metrics = self.eval_fn(model)
            
            training_time = (datetime.now() - start_time).total_seconds()
            
            all_metrics = {**train_metrics, **eval_metrics}
            
            # Compute difference from baseline
            baseline_comparison = {}
            if self.baseline_result:
                for key, value in all_metrics.items():
                    baseline_value = self.baseline_result.metrics.get(key, 0)
                    if baseline_value != 0:
                        diff_pct = ((value - baseline_value) / abs(baseline_value)) * 100
                        baseline_comparison[key] = diff_pct
            
            result = AblationResult(
                config=ablation_config,
                metrics=all_metrics,
                baseline_comparison=baseline_comparison,
                training_time_seconds=training_time
            )
            
            self.ablation_results.append(result)
            
            self.logger.info(
                f"Ablation '{ablation_config.name}' completed. "
                f"Key changes: {list(baseline_comparison.items())[:3]}"
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"Ablation '{ablation_config.name}' failed: {e}")
            
            return AblationResult(
                config=ablation_config,
                metrics={},
                baseline_comparison={},
                training_time_seconds=0,
                notes=f"Failed: {str(e)}"
            )
    
    def run_all_ablations(
        self,
        ablation_configs: List[AblationConfig],
        base_config: Dict[str, Any]
    ) -> List[AblationResult]:
        """Run all ablation experiments."""
        # Run baseline first
        if self.baseline_result is None:
            self.run_baseline(base_config)
        
        # Run each ablation
        results = []
        for config in ablation_configs:
            result = self.run_ablation(config, base_config)
            results.append(result)
            
            # Log to MLflow
            if self.metrics_logger:
                self.metrics_logger.log_metrics(
                    {f"ablation/{config.name}/{k}": v for k, v in result.metrics.items()}
                )
        
        return results
    
    def generate_report(self) -> Dict[str, Any]:
        """Generate comprehensive ablation report."""
        if self.baseline_result is None:
            return {"error": "No baseline result"}
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "baseline": self.baseline_result.to_dict(),
            "ablations": [r.to_dict() for r in self.ablation_results],
            "summary": self._generate_summary()
        }
        
        # Save report
        report_path = self.output_dir / f"ablation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.logger.info(f"Report saved to {report_path}")
        
        return report
    
    def _generate_summary(self) -> Dict[str, Any]:
        """Generate summary statistics from ablation results."""
        if not self.ablation_results:
            return {}
        
        # Find most impactful ablations
        impact_scores = {}
        
        for result in self.ablation_results:
            if result.baseline_comparison:
                # Use mean absolute change as impact score
                impact = np.mean([abs(v) for v in result.baseline_comparison.values()])
                impact_scores[result.config.name] = impact
        
        sorted_by_impact = sorted(impact_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Component importance ranking
        component_impact = {}
        for result in self.ablation_results:
            for component in result.config.components_disabled:
                if component not in component_impact:
                    component_impact[component] = []
                if result.baseline_comparison:
                    component_impact[component].append(
                        np.mean([v for v in result.baseline_comparison.values()])
                    )
        
        component_ranking = {
            k: float(np.mean(v)) for k, v in component_impact.items() if v
        }
        
        return {
            "num_ablations": len(self.ablation_results),
            "most_impactful_ablations": sorted_by_impact[:5],
            "component_importance": sorted(
                component_ranking.items(), 
                key=lambda x: abs(x[1]), 
                reverse=True
            ),
            "total_training_time_hours": sum(
                r.training_time_seconds for r in self.ablation_results
            ) / 3600
        }
    
    def plot_ablation_comparison(
        self,
        metric_name: str,
        output_path: Optional[str] = None
    ) -> Optional[str]:
        """
        Create bar chart comparing ablation results for a specific metric.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return None
        
        if not self.ablation_results:
            return None
        
        names = ["baseline"] + [r.config.name for r in self.ablation_results]
        values = [self.baseline_result.metrics.get(metric_name, 0)]
        values.extend([r.metrics.get(metric_name, 0) for r in self.ablation_results])
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        colors = ['green'] + ['blue' if v >= values[0] else 'red' for v in values[1:]]
        bars = ax.bar(names, values, color=colors, alpha=0.7)
        
        ax.axhline(y=values[0], color='green', linestyle='--', alpha=0.5, label='Baseline')
        ax.set_ylabel(metric_name)
        ax.set_title(f'Ablation Study: {metric_name}')
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01 * max(values),
                f'{val:.3f}',
                ha='center',
                va='bottom',
                fontsize=8
            )
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            return output_path
        else:
            plt.close()
            return None


def create_ablation_study(
    model_factory: Callable,
    train_fn: Callable,
    eval_fn: Callable
) -> AblationStudy:
    """Factory function to create ablation study."""
    return AblationStudy(model_factory, train_fn, eval_fn)
