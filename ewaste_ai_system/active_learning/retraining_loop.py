"""
Retraining Loop module for E-Waste AI System.
Incremental model retraining with active learning.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, field
from pathlib import Path
import json
from datetime import datetime

from active_learning.uncertainty_sampling import (
    UncertaintySampler, Sample, HybridSampler, create_sampler
)
from utils.config import get_config, ActiveLearningConfig
from utils.logger import get_logger, MetricsLogger


@dataclass
class RetrainingCheckpoint:
    """Checkpoint for retraining state."""
    iteration: int
    model_path: str
    labeled_count: int
    unlabeled_count: int
    metrics: Dict[str, float]
    timestamp: str
    
    def to_dict(self) -> Dict:
        return {
            "iteration": self.iteration,
            "model_path": self.model_path,
            "labeled_count": self.labeled_count,
            "unlabeled_count": self.unlabeled_count,
            "metrics": self.metrics,
            "timestamp": self.timestamp
        }


class RetrainingLoop:
    """
    Active learning retraining loop.
    Orchestrates sample selection, labeling, and model updates.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        train_fn: Callable,
        eval_fn: Callable,
        config: Optional[ActiveLearningConfig] = None,
        sampler_strategy: str = "hybrid",
        checkpoint_dir: Optional[str] = None
    ):
        """
        Args:
            model: PyTorch model to retrain
            train_fn: Function to train model: train_fn(model, data, labels) -> metrics
            eval_fn: Function to evaluate model: eval_fn(model, data, labels) -> metrics
            config: Active learning configuration
            sampler_strategy: Sampling strategy
            checkpoint_dir: Directory for checkpoints
        """
        self.config = config or get_config().active_learning
        self.logger = get_logger("RetrainingLoop")
        
        self.model = model
        self.train_fn = train_fn
        self.eval_fn = eval_fn
        
        # Create sampler
        self.sampler = create_sampler(sampler_strategy, self.config)
        
        # Checkpoint management
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else Path("checkpoints/active_learning")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # State tracking
        self.current_iteration = 0
        self.checkpoints: List[RetrainingCheckpoint] = []
        self.performance_history: List[Dict[str, float]] = []
        
        # Oracle (human-in-the-loop simulator)
        self.oracle: Optional[Callable] = None
        
        # Metrics logger
        self.metrics_logger = MetricsLogger("active_learning")
    
    def set_oracle(self, oracle_fn: Callable) -> None:
        """
        Set oracle function for labeling.
        
        Args:
            oracle_fn: Function that takes samples and returns labels
                      oracle_fn(samples: List[Sample]) -> List[Any]
        """
        self.oracle = oracle_fn
    
    def initialize_pool(
        self,
        unlabeled_data: List[Any],
        initial_labeled_data: Optional[List[Any]] = None,
        initial_labels: Optional[List[Any]] = None
    ) -> None:
        """
        Initialize the sample pools.
        
        Args:
            unlabeled_data: Unlabeled data samples
            initial_labeled_data: Initial labeled data (optional)
            initial_labels: Labels for initial data
        """
        # Create unlabeled samples
        unlabeled_samples = [
            Sample(sample_id=f"sample_{i}", data=data, is_labeled=False)
            for i, data in enumerate(unlabeled_data)
        ]
        self.sampler.add_samples(unlabeled_samples)
        
        # Add initial labeled samples
        if initial_labeled_data and initial_labels:
            labeled_samples = [
                Sample(
                    sample_id=f"initial_{i}",
                    data=data,
                    is_labeled=True,
                    label=label
                )
                for i, (data, label) in enumerate(zip(initial_labeled_data, initial_labels))
            ]
            self.sampler.add_samples(labeled_samples)
        
        self.logger.info(
            f"Pool initialized: {len(unlabeled_samples)} unlabeled, "
            f"{len(initial_labeled_data or [])} initially labeled"
        )
    
    def query_and_label(
        self,
        num_samples: int
    ) -> List[Sample]:
        """
        Query samples for labeling.
        
        Returns:
            Newly labeled samples
        """
        # Select samples
        selected_samples = self.sampler.select_samples(
            self.model,
            num_samples,
            self.config.strategy
        )
        
        if not selected_samples:
            self.logger.warning("No samples selected for labeling")
            return []
        
        # Get labels from oracle
        if self.oracle is None:
            raise ValueError("Oracle not set. Call set_oracle() first.")
        
        labels = self.oracle(selected_samples)
        
        # Label samples
        self.sampler.label_samples(selected_samples, labels)
        
        return selected_samples
    
    def retrain(self) -> Dict[str, float]:
        """
        Retrain model on current labeled pool.
        
        Returns:
            Training metrics
        """
        data, labels = self.sampler.get_labeled_data()
        
        if not data:
            self.logger.warning("No labeled data for training")
            return {}
        
        # Train
        self.logger.info(f"Retraining on {len(data)} samples")
        metrics = self.train_fn(self.model, data, labels)
        
        return metrics
    
    def evaluate(
        self,
        test_data: List[Any],
        test_labels: List[Any]
    ) -> Dict[str, float]:
        """
        Evaluate model on test set.
        
        Returns:
            Evaluation metrics
        """
        metrics = self.eval_fn(self.model, test_data, test_labels)
        self.performance_history.append(metrics)
        
        return metrics
    
    def run_iteration(
        self,
        test_data: Optional[List[Any]] = None,
        test_labels: Optional[List[Any]] = None
    ) -> Dict[str, Any]:
        """
        Run one active learning iteration.
        
        Returns:
            Iteration results
        """
        self.current_iteration += 1
        iteration_start = datetime.now()
        
        self.logger.info(f"Starting iteration {self.current_iteration}")
        
        # Query and label
        new_samples = self.query_and_label(self.config.query_batch_size)
        
        # Retrain
        train_metrics = self.retrain()
        
        # Evaluate
        eval_metrics = {}
        if test_data and test_labels:
            eval_metrics = self.evaluate(test_data, test_labels)
        
        # Get efficiency metrics
        efficiency = self.sampler.get_label_efficiency()
        
        # Combine results
        results = {
            "iteration": self.current_iteration,
            "new_samples_labeled": len(new_samples),
            "train_metrics": train_metrics,
            "eval_metrics": eval_metrics,
            "efficiency": efficiency,
            "duration_seconds": (datetime.now() - iteration_start).total_seconds()
        }
        
        # Log metrics
        if self.metrics_logger:
            self.metrics_logger.log_metrics({
                f"iteration_{self.current_iteration}/train_loss": train_metrics.get("loss", 0),
                f"iteration_{self.current_iteration}/labeled_count": efficiency["labeled_count"],
                f"iteration_{self.current_iteration}/accuracy": eval_metrics.get("accuracy", 0)
            })
        
        # Save checkpoint
        self._save_checkpoint(results)
        
        return results
    
    def run_loop(
        self,
        max_iterations: Optional[int] = None,
        target_performance: Optional[float] = None,
        test_data: Optional[List[Any]] = None,
        test_labels: Optional[List[Any]] = None,
        patience: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Run complete active learning loop.
        
        Args:
            max_iterations: Maximum iterations
            target_performance: Target metric value to stop early
            test_data: Test data for evaluation
            test_labels: Test labels
            patience: Early stopping patience
        
        Returns:
            List of iteration results
        """
        max_iterations = max_iterations or self.config.max_iterations
        
        all_results = []
        best_performance = 0.0
        patience_counter = 0
        
        self.metrics_logger.start_run(run_name="active_learning_loop")
        
        try:
            for i in range(max_iterations):
                # Check if unlabeled pool is exhausted
                if not self.sampler.unlabeled_pool:
                    self.logger.info("Unlabeled pool exhausted")
                    break
                
                # Run iteration
                results = self.run_iteration(test_data, test_labels)
                all_results.append(results)
                
                # Check performance
                current_perf = results["eval_metrics"].get("accuracy", 0)
                
                if target_performance and current_perf >= target_performance:
                    self.logger.info(f"Target performance {target_performance} reached")
                    break
                
                # Early stopping
                if current_perf > best_performance:
                    best_performance = current_perf
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    self.logger.info(f"Early stopping: no improvement for {patience} iterations")
                    break
                
                self.logger.info(
                    f"Iteration {i+1}/{max_iterations}: "
                    f"labeled={results['efficiency']['labeled_count']}, "
                    f"accuracy={current_perf:.4f}"
                )
        
        finally:
            self.metrics_logger.end_run()
        
        return all_results
    
    def _save_checkpoint(self, results: Dict) -> None:
        """Save training checkpoint."""
        # Save model
        model_path = self.checkpoint_dir / f"model_iter_{self.current_iteration}.pt"
        torch.save(self.model.state_dict(), model_path)
        
        # Create checkpoint record
        checkpoint = RetrainingCheckpoint(
            iteration=self.current_iteration,
            model_path=str(model_path),
            labeled_count=results["efficiency"]["labeled_count"],
            unlabeled_count=results["efficiency"]["unlabeled_count"],
            metrics={**results["train_metrics"], **results["eval_metrics"]},
            timestamp=datetime.now().isoformat()
        )
        
        self.checkpoints.append(checkpoint)
        
        # Save checkpoint metadata
        meta_path = self.checkpoint_dir / "checkpoints.json"
        with open(meta_path, 'w') as f:
            json.dump([c.to_dict() for c in self.checkpoints], f, indent=2)
    
    def load_checkpoint(self, iteration: int) -> None:
        """Load model from checkpoint."""
        for checkpoint in self.checkpoints:
            if checkpoint.iteration == iteration:
                self.model.load_state_dict(torch.load(checkpoint.model_path))
                self.current_iteration = iteration
                self.logger.info(f"Loaded checkpoint from iteration {iteration}")
                return
        
        raise ValueError(f"Checkpoint for iteration {iteration} not found")
    
    def get_learning_curve(self) -> Dict[str, List[float]]:
        """Get learning curve data."""
        iterations = list(range(1, len(self.performance_history) + 1))
        
        curves = {"iteration": iterations}
        
        if self.performance_history:
            for key in self.performance_history[0].keys():
                curves[key] = [h.get(key, 0) for h in self.performance_history]
        
        # Add labeled counts
        labeled_counts = []
        for checkpoint in self.checkpoints:
            labeled_counts.append(checkpoint.labeled_count)
        curves["labeled_count"] = labeled_counts
        
        return curves
    
    def get_efficiency_report(self) -> Dict[str, Any]:
        """Generate efficiency report."""
        if not self.performance_history:
            return {}
        
        final_metrics = self.performance_history[-1]
        final_labeled = self.sampler.get_label_efficiency()["labeled_count"]
        total_samples = self.sampler.get_label_efficiency()["total_samples"]
        
        return {
            "total_iterations": self.current_iteration,
            "final_labeled_count": final_labeled,
            "label_efficiency": final_labeled / max(1, total_samples),
            "final_performance": final_metrics,
            "performance_per_label": {
                k: v / max(1, final_labeled) 
                for k, v in final_metrics.items()
            },
            "checkpoints_saved": len(self.checkpoints)
        }


class SimulatedOracle:
    """
    Simulated oracle for testing active learning.
    Uses ground truth labels with optional noise.
    """
    
    def __init__(
        self,
        ground_truth: Dict[str, Any],
        noise_rate: float = 0.0,
        delay_seconds: float = 0.0
    ):
        """
        Args:
            ground_truth: Dict mapping sample_id to label
            noise_rate: Probability of incorrect label (0-1)
            delay_seconds: Simulated labeling delay
        """
        self.ground_truth = ground_truth
        self.noise_rate = noise_rate
        self.delay_seconds = delay_seconds
        
        self.query_count = 0
        self.noise_count = 0
    
    def __call__(self, samples: List[Sample]) -> List[Any]:
        """Label samples."""
        import time
        
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds * len(samples))
        
        labels = []
        for sample in samples:
            self.query_count += 1
            
            true_label = self.ground_truth.get(sample.sample_id)
            
            if true_label is None:
                # Generate random label if not in ground truth
                labels.append(None)
                continue
            
            # Add noise
            if np.random.random() < self.noise_rate:
                self.noise_count += 1
                if isinstance(true_label, (int, np.integer)):
                    noisy_label = (true_label + np.random.randint(1, 10)) % 10
                else:
                    noisy_label = true_label  # Can't add noise easily
                labels.append(noisy_label)
            else:
                labels.append(true_label)
        
        return labels
    
    def get_stats(self) -> Dict[str, float]:
        return {
            "total_queries": self.query_count,
            "noise_count": self.noise_count,
            "actual_noise_rate": self.noise_count / max(1, self.query_count)
        }


def create_retraining_loop(
    model: torch.nn.Module,
    train_fn: Callable,
    eval_fn: Callable,
    config: Optional[ActiveLearningConfig] = None
) -> RetrainingLoop:
    """Factory function to create retraining loop."""
    return RetrainingLoop(model, train_fn, eval_fn, config)
