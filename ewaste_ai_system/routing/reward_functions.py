"""
Reward Functions module for E-Waste AI System.
Multi-objective reward computation for MORL routing.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
from enum import Enum

from utils.config import get_config, RoutingConfig
from utils.logger import get_logger


class RewardObjective(Enum):
    """Reward objective types."""
    DISTANCE_COST = "distance_cost"
    FUEL_EMISSIONS = "fuel_emissions"
    OVERFLOW_PENALTY = "overflow_penalty"
    MATERIAL_VALUE = "material_value_reward"
    HAZARD_PRIORITY = "hazard_priority"


@dataclass
class RewardComponents:
    """Container for multi-objective reward components."""
    distance_cost: float = 0.0
    fuel_emissions: float = 0.0
    overflow_penalty: float = 0.0
    material_value_reward: float = 0.0
    hazard_priority: float = 0.0
    
    def to_vector(self) -> np.ndarray:
        """Convert to numpy vector."""
        return np.array([
            self.distance_cost,
            self.fuel_emissions,
            self.overflow_penalty,
            self.material_value_reward,
            self.hazard_priority
        ], dtype=np.float32)
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "distance_cost": self.distance_cost,
            "fuel_emissions": self.fuel_emissions,
            "overflow_penalty": self.overflow_penalty,
            "material_value_reward": self.material_value_reward,
            "hazard_priority": self.hazard_priority
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, float]) -> "RewardComponents":
        return cls(**{k: data.get(k, 0.0) for k in cls.__dataclass_fields__})
    
    def scalarize(self, weights: Dict[str, float]) -> float:
        """Weighted sum scalarization."""
        total = 0.0
        for key, value in self.to_dict().items():
            total += weights.get(key, 0.2) * value
        return total
    
    def __add__(self, other: "RewardComponents") -> "RewardComponents":
        return RewardComponents(
            distance_cost=self.distance_cost + other.distance_cost,
            fuel_emissions=self.fuel_emissions + other.fuel_emissions,
            overflow_penalty=self.overflow_penalty + other.overflow_penalty,
            material_value_reward=self.material_value_reward + other.material_value_reward,
            hazard_priority=self.hazard_priority + other.hazard_priority
        )


class RewardNormalizer:
    """
    Online normalizer for reward components.
    Maintains running statistics for each objective.
    """
    
    def __init__(self, num_objectives: int = 5, epsilon: float = 1e-8):
        self.num_objectives = num_objectives
        self.epsilon = epsilon
        
        self.running_mean = np.zeros(num_objectives)
        self.running_var = np.ones(num_objectives)
        self.count = 0
    
    def update(self, rewards: np.ndarray) -> None:
        """Update running statistics with new rewards."""
        self.count += 1
        delta = rewards - self.running_mean
        self.running_mean += delta / self.count
        delta2 = rewards - self.running_mean
        self.running_var += (delta * delta2 - self.running_var) / self.count
    
    def normalize(self, rewards: np.ndarray) -> np.ndarray:
        """Normalize rewards using running statistics."""
        std = np.sqrt(self.running_var + self.epsilon)
        return (rewards - self.running_mean) / std
    
    def reset(self) -> None:
        """Reset statistics."""
        self.running_mean = np.zeros(self.num_objectives)
        self.running_var = np.ones(self.num_objectives)
        self.count = 0


class MultiObjectiveRewardFunction:
    """
    Multi-objective reward function for e-waste collection routing.
    Computes reward vectors and supports various scalarization methods.
    """
    
    def __init__(
        self,
        config: Optional[RoutingConfig] = None,
        normalize: bool = True
    ):
        self.config = config or get_config().routing
        self.logger = get_logger("RewardFunction")
        
        self.weights = self.config.objective_weights
        self.normalizer = RewardNormalizer() if normalize else None
        
        # Reward scaling factors
        self.scales = {
            "distance_cost": 0.5,
            "fuel_emissions": 0.3,
            "overflow_penalty": 5.0,
            "material_value_reward": 0.1,
            "hazard_priority": 2.0
        }
    
    def compute_distance_reward(
        self,
        distance_km: float,
        max_distance: float = 50.0
    ) -> float:
        """
        Compute distance cost penalty.
        Penalizes longer routes.
        """
        normalized_dist = min(distance_km / max_distance, 1.0)
        return -normalized_dist * self.scales["distance_cost"]
    
    def compute_emissions_reward(
        self,
        emissions_kg: float,
        max_emissions: float = 20.0
    ) -> float:
        """
        Compute emissions penalty.
        Penalizes higher CO2 emissions.
        """
        normalized_emissions = min(emissions_kg / max_emissions, 1.0)
        return -normalized_emissions * self.scales["fuel_emissions"]
    
    def compute_overflow_reward(
        self,
        fill_level: float,
        threshold: float = 0.9
    ) -> float:
        """
        Compute overflow penalty/reward.
        Penalizes if bin was overflowing when collected.
        Rewards timely collection.
        """
        if fill_level >= threshold:
            # Penalty for overflow
            penalty = (fill_level - threshold) / (1.0 - threshold + 1e-6)
            return -penalty * self.scales["overflow_penalty"]
        else:
            # Small bonus for proactive collection
            return (threshold - fill_level) * 0.5
    
    def compute_value_reward(
        self,
        material_value_usd: float,
        max_value: float = 100.0
    ) -> float:
        """
        Compute material value reward.
        Rewards collecting high-value materials.
        """
        normalized_value = min(material_value_usd / max_value, 1.0)
        return normalized_value * self.scales["material_value_reward"]
    
    def compute_hazard_reward(
        self,
        hazard_score: float,
        collected: bool = True
    ) -> float:
        """
        Compute hazard priority reward.
        Rewards collecting hazardous materials promptly.
        """
        if collected:
            return hazard_score * self.scales["hazard_priority"]
        else:
            # Penalty for leaving hazardous materials uncollected
            return -hazard_score * self.scales["hazard_priority"] * 0.5
    
    def compute_step_reward(
        self,
        distance_traveled: float,
        emissions: float,
        bin_fill_level: float,
        material_value: float,
        hazard_score: float,
        bin_collected: bool
    ) -> RewardComponents:
        """
        Compute reward components for a single action step.
        
        Args:
            distance_traveled: Distance traveled in km
            emissions: CO2 emissions in kg
            bin_fill_level: Fill level of target bin (0-1)
            material_value: Value of materials in bin (USD)
            hazard_score: Hazard score of bin contents (0-1)
            bin_collected: Whether bin was actually collected
        
        Returns:
            RewardComponents with all objective values
        """
        rewards = RewardComponents(
            distance_cost=self.compute_distance_reward(distance_traveled),
            fuel_emissions=self.compute_emissions_reward(emissions),
            overflow_penalty=self.compute_overflow_reward(bin_fill_level),
            material_value_reward=self.compute_value_reward(material_value) if bin_collected else 0.0,
            hazard_priority=self.compute_hazard_reward(hazard_score, bin_collected)
        )
        
        # Update normalizer
        if self.normalizer:
            self.normalizer.update(rewards.to_vector())
        
        return rewards
    
    def scalarize(
        self,
        rewards: RewardComponents,
        method: str = "weighted_sum",
        preference: Optional[np.ndarray] = None
    ) -> float:
        """
        Scalarize multi-objective rewards.
        
        Args:
            rewards: Multi-objective reward components
            method: Scalarization method
                - "weighted_sum": Linear weighted sum
                - "tchebycheff": Tchebycheff scalarization
                - "achievement": Achievement scalarizing function
            preference: Preference vector for scalarization
        
        Returns:
            Scalar reward value
        """
        reward_vec = rewards.to_vector()
        
        if self.normalizer and self.normalizer.count > 100:
            reward_vec = self.normalizer.normalize(reward_vec)
        
        weights = np.array([
            self.weights["distance_cost"],
            self.weights["fuel_emissions"],
            self.weights["overflow_penalty"],
            self.weights["material_value_reward"],
            self.weights["hazard_priority"]
        ])
        
        if preference is not None:
            weights = preference
        
        if method == "weighted_sum":
            return float(np.dot(weights, reward_vec))
        
        elif method == "tchebycheff":
            # Reference point (ideal solution)
            reference = np.array([0, 0, 1, 1, 1])  # Max for positive objectives
            weighted_diff = weights * np.abs(reference - reward_vec)
            return -float(np.max(weighted_diff))  # Minimize max weighted deviation
        
        elif method == "achievement":
            # Achievement scalarizing function
            reference = np.array([0, 0, 1, 1, 1])
            diff = reference - reward_vec
            return -float(np.max(weights * diff) + 0.01 * np.sum(weights * diff))
        
        else:
            return float(np.dot(weights, reward_vec))
    
    def compute_pareto_dominance(
        self,
        rewards_a: RewardComponents,
        rewards_b: RewardComponents
    ) -> int:
        """
        Check Pareto dominance between two reward vectors.
        
        Returns:
            1 if a dominates b
            -1 if b dominates a
            0 if neither dominates
        """
        vec_a = rewards_a.to_vector()
        vec_b = rewards_b.to_vector()
        
        a_better = vec_a >= vec_b
        b_better = vec_b >= vec_a
        
        if all(a_better) and any(vec_a > vec_b):
            return 1
        elif all(b_better) and any(vec_b > vec_a):
            return -1
        else:
            return 0
    
    def get_pareto_front(
        self,
        reward_history: List[RewardComponents]
    ) -> List[RewardComponents]:
        """
        Extract Pareto front from reward history.
        
        Returns:
            Non-dominated reward vectors
        """
        pareto_front = []
        
        for i, rewards_i in enumerate(reward_history):
            is_dominated = False
            
            for j, rewards_j in enumerate(reward_history):
                if i != j and self.compute_pareto_dominance(rewards_j, rewards_i) == 1:
                    is_dominated = True
                    break
            
            if not is_dominated:
                pareto_front.append(rewards_i)
        
        return pareto_front
    
    def set_weights(self, weights: Dict[str, float]) -> None:
        """Update objective weights."""
        for key in self.weights:
            if key in weights:
                self.weights[key] = weights[key]
        
        # Normalize weights
        total = sum(self.weights.values())
        self.weights = {k: v/total for k, v in self.weights.items()}
    
    def reset(self) -> None:
        """Reset reward function state."""
        if self.normalizer:
            self.normalizer.reset()


class ShapedRewardFunction(MultiObjectiveRewardFunction):
    """
    Reward function with potential-based shaping for faster learning.
    """
    
    def __init__(
        self,
        config: Optional[RoutingConfig] = None,
        normalize: bool = True,
        gamma: float = 0.99
    ):
        super().__init__(config, normalize)
        self.gamma = gamma
        self.previous_potential: Optional[float] = None
    
    def compute_potential(
        self,
        state: Dict
    ) -> float:
        """
        Compute state potential for reward shaping.
        Higher potential = better state.
        """
        # Potential based on remaining high-priority bins
        priority_bins = state.get("priority_bins", [])
        num_priority = len(priority_bins)
        
        # Vehicle load efficiency
        vehicles = state.get("vehicles", {})
        avg_load = np.mean([v.get("load_ratio", 0) for v in vehicles.values()]) if vehicles else 0
        
        # Progress toward completion
        completion = 1.0 - (num_priority / max(1, state.get("total_bins", 50)))
        
        potential = completion * 10 + avg_load * 2 - num_priority * 0.5
        
        return potential
    
    def compute_shaped_reward(
        self,
        base_rewards: RewardComponents,
        current_state: Dict,
        next_state: Dict
    ) -> Tuple[RewardComponents, float]:
        """
        Compute shaped reward with potential-based additions.
        
        Returns:
            (base_rewards, shaping_bonus)
        """
        current_potential = self.compute_potential(current_state)
        next_potential = self.compute_potential(next_state)
        
        shaping_bonus = self.gamma * next_potential - current_potential
        
        self.previous_potential = next_potential
        
        return base_rewards, shaping_bonus


def create_reward_function(
    config: Optional[RoutingConfig] = None,
    shaped: bool = False
) -> MultiObjectiveRewardFunction:
    """Factory function to create reward function."""
    if shaped:
        return ShapedRewardFunction(config)
    return MultiObjectiveRewardFunction(config)
