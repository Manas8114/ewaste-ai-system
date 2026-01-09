"""
Uncertainty Sampling module for E-Waste AI System.
Active learning strategies for efficient data labeling.
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import heapq

from utils.config import get_config, ActiveLearningConfig
from utils.logger import get_logger


class SamplingStrategy(Enum):
    """Active learning sampling strategies."""
    RANDOM = "random"
    UNCERTAINTY = "uncertainty"
    MARGIN = "margin"
    ENTROPY = "entropy"
    LEAST_CONFIDENCE = "least_confidence"
    BADGE = "badge"  # Batch Active learning by Diverse Gradient Embeddings


@dataclass
class Sample:
    """A data sample for active learning."""
    sample_id: str
    data: any
    is_labeled: bool = False
    label: Optional[any] = None
    uncertainty_score: float = 0.0
    acquisition_score: float = 0.0
    metadata: Dict = field(default_factory=dict)


class UncertaintySampler:
    """
    Active learning sampler using uncertainty-based strategies.
    Selects most informative samples for labeling.
    """
    
    def __init__(
        self,
        config: Optional[ActiveLearningConfig] = None,
        strategy: str = "uncertainty"
    ):
        self.config = config or get_config().active_learning
        self.strategy = SamplingStrategy(strategy)
        self.logger = get_logger("UncertaintySampler")
        
        # Sample pool
        self.unlabeled_pool: List[Sample] = []
        self.labeled_pool: List[Sample] = []
        
        # Query history
        self.query_history: List[List[str]] = []
    
    def add_samples(self, samples: List[Sample]) -> None:
        """Add samples to the unlabeled pool."""
        for sample in samples:
            if sample.is_labeled:
                self.labeled_pool.append(sample)
            else:
                self.unlabeled_pool.append(sample)
    
    def compute_uncertainty(
        self,
        model: torch.nn.Module,
        samples: List[Sample],
        num_mc_samples: int = 10
    ) -> List[float]:
        """
        Compute uncertainty scores using Monte Carlo Dropout.
        
        Args:
            model: PyTorch model (must have dropout layers)
            samples: Samples to score
            num_mc_samples: Number of MC forward passes
        
        Returns:
            List of uncertainty scores
        """
        model.train()  # Enable dropout
        
        uncertainties = []
        
        for sample in samples:
            data = sample.data
            if isinstance(data, np.ndarray):
                data = torch.from_numpy(data)
            if data.dim() == 3:
                data = data.unsqueeze(0)
            
            # Monte Carlo sampling
            predictions = []
            with torch.no_grad():
                for _ in range(num_mc_samples):
                    output = model(data)
                    if isinstance(output, dict):
                        output = output.get("logits", output.get("value_pred", output))
                    if isinstance(output, torch.Tensor):
                        predictions.append(output.cpu().numpy())
            
            if predictions:
                predictions = np.array(predictions)
                
                if self.strategy == SamplingStrategy.UNCERTAINTY:
                    # Variance-based uncertainty
                    uncertainty = predictions.var(axis=0).mean()
                elif self.strategy == SamplingStrategy.ENTROPY:
                    # Predictive entropy
                    mean_pred = predictions.mean(axis=0)
                    if mean_pred.ndim > 1 and mean_pred.shape[-1] > 1:
                        # Classification - use softmax entropy
                        probs = np.exp(mean_pred) / np.exp(mean_pred).sum(axis=-1, keepdims=True)
                        entropy = -np.sum(probs * np.log(probs + 1e-10), axis=-1)
                        uncertainty = entropy.mean()
                    else:
                        # Regression - use variance
                        uncertainty = predictions.var(axis=0).mean()
                else:
                    uncertainty = predictions.var(axis=0).mean()
                
                uncertainties.append(float(uncertainty))
            else:
                uncertainties.append(0.0)
        
        model.eval()
        
        return uncertainties
    
    def compute_margin(
        self,
        model: torch.nn.Module,
        samples: List[Sample]
    ) -> List[float]:
        """
        Compute margin-based uncertainty (for classification).
        Margin = difference between top two class probabilities.
        """
        model.eval()
        margins = []
        
        with torch.no_grad():
            for sample in samples:
                data = sample.data
                if isinstance(data, np.ndarray):
                    data = torch.from_numpy(data)
                if data.dim() == 3:
                    data = data.unsqueeze(0)
                
                output = model(data)
                if isinstance(output, dict):
                    output = output.get("logits", output.get("class_logits", None))
                
                if output is not None and output.dim() >= 2:
                    probs = torch.softmax(output, dim=-1)
                    sorted_probs = probs.sort(dim=-1, descending=True)[0]
                    
                    if sorted_probs.shape[-1] >= 2:
                        margin = (sorted_probs[..., 0] - sorted_probs[..., 1]).mean().item()
                    else:
                        margin = 1.0
                    
                    # Lower margin = higher uncertainty
                    margins.append(1.0 - margin)
                else:
                    margins.append(0.0)
        
        return margins
    
    def compute_least_confidence(
        self,
        model: torch.nn.Module,
        samples: List[Sample]
    ) -> List[float]:
        """
        Compute least confidence scores.
        Score = 1 - max(class probabilities)
        """
        model.eval()
        scores = []
        
        with torch.no_grad():
            for sample in samples:
                data = sample.data
                if isinstance(data, np.ndarray):
                    data = torch.from_numpy(data)
                if data.dim() == 3:
                    data = data.unsqueeze(0)
                
                output = model(data)
                if isinstance(output, dict):
                    output = output.get("logits", output.get("class_logits", None))
                
                if output is not None:
                    probs = torch.softmax(output, dim=-1)
                    max_prob = probs.max(dim=-1)[0].mean().item()
                    scores.append(1.0 - max_prob)
                else:
                    scores.append(0.0)
        
        return scores
    
    def select_samples(
        self,
        model: torch.nn.Module,
        num_samples: int,
        strategy: Optional[str] = None
    ) -> List[Sample]:
        """
        Select most informative samples for labeling.
        
        Args:
            model: Current model for uncertainty estimation
            num_samples: Number of samples to select
            strategy: Override sampling strategy
        
        Returns:
            Selected samples
        """
        if not self.unlabeled_pool:
            self.logger.warning("No unlabeled samples available")
            return []
        
        strategy = SamplingStrategy(strategy) if strategy else self.strategy
        
        # Compute acquisition scores
        if strategy == SamplingStrategy.RANDOM:
            # Random sampling
            indices = np.random.choice(
                len(self.unlabeled_pool),
                size=min(num_samples, len(self.unlabeled_pool)),
                replace=False
            )
            scores = np.zeros(len(self.unlabeled_pool))
        
        elif strategy == SamplingStrategy.MARGIN:
            scores = self.compute_margin(model, self.unlabeled_pool)
        
        elif strategy == SamplingStrategy.LEAST_CONFIDENCE:
            scores = self.compute_least_confidence(model, self.unlabeled_pool)
        
        else:  # uncertainty, entropy
            scores = self.compute_uncertainty(model, self.unlabeled_pool)
        
        # Update sample scores
        for i, score in enumerate(scores):
            self.unlabeled_pool[i].acquisition_score = score
        
        # Select top-k samples
        if strategy != SamplingStrategy.RANDOM:
            indices = np.argsort(scores)[::-1][:num_samples]
        
        selected = [self.unlabeled_pool[i] for i in indices]
        
        # Record query
        self.query_history.append([s.sample_id for s in selected])
        
        self.logger.info(f"Selected {len(selected)} samples using {strategy.value}")
        
        return selected
    
    def label_samples(
        self,
        samples: List[Sample],
        labels: List[any]
    ) -> None:
        """
        Label selected samples and move to labeled pool.
        """
        for sample, label in zip(samples, labels):
            sample.is_labeled = True
            sample.label = label
            
            # Move from unlabeled to labeled pool
            if sample in self.unlabeled_pool:
                self.unlabeled_pool.remove(sample)
            
            self.labeled_pool.append(sample)
        
        self.logger.info(f"Labeled {len(samples)} samples. Pool: {len(self.labeled_pool)} labeled, {len(self.unlabeled_pool)} unlabeled")
    
    def get_labeled_data(self) -> Tuple[List[any], List[any]]:
        """Get all labeled data and labels."""
        data = [s.data for s in self.labeled_pool]
        labels = [s.label for s in self.labeled_pool]
        return data, labels
    
    def get_label_efficiency(self) -> Dict[str, float]:
        """Calculate labeling efficiency metrics."""
        total_samples = len(self.unlabeled_pool) + len(self.labeled_pool)
        labeled_ratio = len(self.labeled_pool) / max(1, total_samples)
        
        return {
            "total_samples": total_samples,
            "labeled_count": len(self.labeled_pool),
            "unlabeled_count": len(self.unlabeled_pool),
            "labeled_ratio": labeled_ratio,
            "num_queries": len(self.query_history),
            "avg_batch_size": np.mean([len(q) for q in self.query_history]) if self.query_history else 0
        }


class DiversitySampler:
    """
    Active learning sampler using diversity-based selection.
    Selects samples that are diverse in feature space.
    """
    
    def __init__(self, config: Optional[ActiveLearningConfig] = None):
        self.config = config or get_config().active_learning
        self.logger = get_logger("DiversitySampler")
    
    def compute_embeddings(
        self,
        model: torch.nn.Module,
        samples: List[Sample]
    ) -> np.ndarray:
        """Extract feature embeddings for samples."""
        model.eval()
        embeddings = []
        
        with torch.no_grad():
            for sample in samples:
                data = sample.data
                if isinstance(data, np.ndarray):
                    data = torch.from_numpy(data)
                if data.dim() == 3:
                    data = data.unsqueeze(0)
                
                output = model(data)
                
                # Get intermediate features
                if isinstance(output, dict) and "features" in output:
                    emb = output["features"]
                elif hasattr(model, "extract_features"):
                    emb = model.extract_features(data)
                else:
                    emb = output
                
                if isinstance(emb, torch.Tensor):
                    if emb.dim() > 2:
                        emb = emb.mean(dim=[2, 3])  # Global average pooling
                    embeddings.append(emb.cpu().numpy().flatten())
        
        return np.array(embeddings) if embeddings else np.array([])
    
    def select_diverse(
        self,
        model: torch.nn.Module,
        samples: List[Sample],
        num_samples: int
    ) -> List[Sample]:
        """
        Select diverse samples using CoreSet algorithm.
        """
        if len(samples) <= num_samples:
            return samples
        
        embeddings = self.compute_embeddings(model, samples)
        
        if len(embeddings) == 0:
            return samples[:num_samples]
        
        # Greedy CoreSet selection
        selected_indices = []
        selected_indices.append(np.random.randint(len(samples)))
        
        min_distances = np.full(len(samples), np.inf)
        
        while len(selected_indices) < num_samples:
            # Update minimum distances
            last_selected = embeddings[selected_indices[-1]]
            distances = np.linalg.norm(embeddings - last_selected, axis=1)
            min_distances = np.minimum(min_distances, distances)
            
            # Select point with maximum minimum distance
            min_distances[selected_indices] = -1  # Exclude already selected
            next_idx = np.argmax(min_distances)
            selected_indices.append(next_idx)
        
        return [samples[i] for i in selected_indices]


class HybridSampler:
    """
    Hybrid active learning sampler combining uncertainty and diversity.
    """
    
    def __init__(
        self,
        config: Optional[ActiveLearningConfig] = None,
        uncertainty_weight: float = 0.6,
        diversity_weight: float = 0.4
    ):
        self.config = config or get_config().active_learning
        self.uncertainty_sampler = UncertaintySampler(config)
        self.diversity_sampler = DiversitySampler(config)
        
        self.uncertainty_weight = uncertainty_weight
        self.diversity_weight = diversity_weight
        
        self.logger = get_logger("HybridSampler")
    
    def select_samples(
        self,
        model: torch.nn.Module,
        samples: List[Sample],
        num_samples: int
    ) -> List[Sample]:
        """
        Select samples using combined uncertainty and diversity.
        """
        if len(samples) <= num_samples:
            return samples
        
        # First, get top-k by uncertainty (larger pool)
        k_uncertain = min(len(samples), num_samples * 3)
        
        # Compute uncertainty scores
        uncertainty_scores = self.uncertainty_sampler.compute_uncertainty(model, samples)
        
        # Get indices of top uncertain samples
        uncertain_indices = np.argsort(uncertainty_scores)[::-1][:k_uncertain]
        uncertain_samples = [samples[i] for i in uncertain_indices]
        
        # Then select diverse samples from this pool
        selected = self.diversity_sampler.select_diverse(
            model, uncertain_samples, num_samples
        )
        
        self.logger.info(
            f"Selected {len(selected)} samples "
            f"(top-{k_uncertain} uncertain -> {num_samples} diverse)"
        )
        
        return selected


def create_sampler(
    strategy: str = "uncertainty",
    config: Optional[ActiveLearningConfig] = None
) -> UncertaintySampler:
    """Factory function to create appropriate sampler."""
    if strategy == "hybrid":
        return HybridSampler(config)
    elif strategy == "diversity":
        return DiversitySampler(config)
    else:
        return UncertaintySampler(config, strategy)
