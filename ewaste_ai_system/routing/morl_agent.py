"""
MORL Agent module for E-Waste AI System.
Multi-Objective Reinforcement Learning agent for route optimization.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import deque
import random
import copy

try:
    from torch_geometric.data import Data
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False

from routing.gnn_encoder import RoutingGNNEncoder, create_gnn_encoder
from routing.reward_functions import (
    MultiObjectiveRewardFunction, RewardComponents, 
    create_reward_function
)
from utils.config import get_config, RoutingConfig
from utils.logger import get_logger


@dataclass
class Transition:
    """Single transition in replay buffer."""
    state: Dict[str, Any]
    action: int
    reward: RewardComponents
    next_state: Dict[str, Any]
    done: bool
    info: Dict[str, Any] = field(default_factory=dict)


class ReplayBuffer:
    """Experience replay buffer for MORL training."""
    
    def __init__(self, capacity: int = 100000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, transition: Transition) -> None:
        """Add transition to buffer."""
        self.buffer.append(transition)
    
    def sample(self, batch_size: int) -> List[Transition]:
        """Sample batch of transitions."""
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))
    
    def __len__(self) -> int:
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """Prioritized experience replay buffer."""
    
    def __init__(
        self,
        capacity: int = 100000,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001
    ):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.max_priority = 1.0
    
    def push(self, transition: Transition) -> None:
        """Add transition with maximum priority."""
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
        
        self.priorities[self.position] = self.max_priority
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int) -> Tuple[List[Transition], np.ndarray, np.ndarray]:
        """Sample batch with importance weights."""
        n = len(self.buffer)
        priorities = self.priorities[:n]
        
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        indices = np.random.choice(n, size=batch_size, p=probabilities)
        
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        weights = (n * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()
        
        transitions = [self.buffer[i] for i in indices]
        
        return transitions, indices, weights
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        """Update priorities for sampled transitions."""
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority + 1e-6
            self.max_priority = max(self.max_priority, priority)
    
    def __len__(self) -> int:
        return len(self.buffer)


class QNetwork(nn.Module):
    """
    Q-Network for multi-objective DQN.
    Outputs Q-values for each action as vectors (one per objective).
    """
    
    def __init__(
        self,
        gnn_encoder: RoutingGNNEncoder,
        num_actions: int,
        num_objectives: int = 5,
        hidden_dim: int = 256
    ):
        super().__init__()
        
        self.gnn_encoder = gnn_encoder
        self.num_actions = num_actions
        self.num_objectives = num_objectives
        
        encoder_output_dim = gnn_encoder.output_dim
        
        # Q-value heads (one per objective)
        self.q_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(encoder_output_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, num_actions)
            )
            for _ in range(num_objectives)
        ])
    
    def forward(
        self,
        graph_data: Data,
        vehicle_state: torch.Tensor,
        global_state: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Returns:
            Q-values tensor [batch, num_actions, num_objectives]
        """
        _, combined_embedding = self.gnn_encoder(
            graph_data, vehicle_state, global_state
        )
        
        q_values = []
        for head in self.q_heads:
            q = head(combined_embedding)  # [batch, num_actions]
            q_values.append(q)
        
        # Stack: [batch, num_actions, num_objectives]
        return torch.stack(q_values, dim=-1)
    
    def get_node_q_values(
        self,
        graph_data: Data,
        vehicle_state: torch.Tensor,
        global_state: torch.Tensor
    ) -> torch.Tensor:
        """
        Get Q-values for each node as action.
        Uses node embeddings directly.
        
        Returns:
            Q-values [num_nodes, num_objectives]
        """
        node_embeddings, combined = self.gnn_encoder(
            graph_data, vehicle_state, global_state
        )
        
        # Project node embeddings to Q-values
        q_values = []
        for i, head in enumerate(self.q_heads):
            # Use first layer of head
            hidden = head[0](combined)  # Shared representation
            # Compute similarity with each node
            scores = torch.matmul(node_embeddings, hidden.squeeze().unsqueeze(-1)).squeeze(-1)
            q_values.append(scores)
        
        return torch.stack(q_values, dim=-1)


class MORLAgent:
    """
    Multi-Objective Reinforcement Learning Agent.
    Uses GNN for state encoding and multi-head Q-network for learning.
    """
    
    def __init__(
        self,
        num_actions: int,
        config: Optional[RoutingConfig] = None,
        device: str = "cpu"
    ):
        self.config = config or get_config().routing
        self.device = torch.device(device)
        self.logger = get_logger("MORLAgent")
        
        self.num_actions = num_actions
        self.num_objectives = self.config.num_objectives
        
        # Networks
        self.gnn_encoder = create_gnn_encoder(self.config).to(self.device)
        
        self.q_network = QNetwork(
            self.gnn_encoder,
            num_actions,
            self.num_objectives,
            hidden_dim=self.config.gnn_hidden_dim * 2
        ).to(self.device)
        
        self.target_network = copy.deepcopy(self.q_network).to(self.device)
        self.target_network.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.q_network.parameters(),
            lr=self.config.learning_rate
        )
        
        # Replay buffer
        self.buffer = PrioritizedReplayBuffer(capacity=self.config.buffer_size)
        
        # Reward function
        self.reward_fn = create_reward_function(self.config)
        
        # Training state
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        self.training_step = 0
        
        # Current preference vector
        self.preference = np.array(list(self.config.objective_weights.values()))
        self.preference = self.preference / self.preference.sum()
        
        # Statistics
        self.episode_rewards: List[RewardComponents] = []
        self.losses: List[float] = []
    
    def set_preference(self, preference: Dict[str, float]) -> None:
        """Set preference vector for scalarization."""
        self.preference = np.array([
            preference.get("distance_cost", 0.2),
            preference.get("fuel_emissions", 0.2),
            preference.get("overflow_penalty", 0.2),
            preference.get("material_value_reward", 0.2),
            preference.get("hazard_priority", 0.2)
        ])
        self.preference = self.preference / self.preference.sum()
    
    def _prepare_state(
        self,
        state: Dict[str, Any]
    ) -> Tuple[Data, torch.Tensor, torch.Tensor]:
        """Prepare state for network input."""
        graph_data = state.get("graph_data")
        
        if graph_data is None:
            raise ValueError("State must contain graph_data")
        
        # Vehicle state
        vehicles = state.get("vehicles", {})
        if vehicles:
            vid = list(vehicles.keys())[0]
            v = vehicles[vid]
            vehicle_state = torch.tensor([
                v.get("load_ratio", 0.0),
                v.get("remaining_capacity", 500.0) / 500.0,
                float(v.get("is_active", True)),
                0.0  # Placeholder
            ], dtype=torch.float32).unsqueeze(0).to(self.device)
        else:
            vehicle_state = torch.zeros(1, 4).to(self.device)
        
        # Global state
        g = state.get("global_state", {})
        global_state = torch.tensor([
            g.get("step", 0) / 200.0,
            g.get("hour_of_day", 12) / 24.0,
            g.get("day_of_week", 0) / 7.0,
            0.0  # Placeholder
        ], dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # Ensure graph data is on device
        if hasattr(graph_data, 'x'):
            graph_data = Data(
                x=graph_data.x.to(self.device),
                edge_index=graph_data.edge_index.to(self.device),
                edge_attr=graph_data.edge_attr.to(self.device) if hasattr(graph_data, 'edge_attr') else None
            )
        
        return graph_data, vehicle_state, global_state
    
    def select_action(
        self,
        state: Dict[str, Any],
        valid_actions: List[int],
        training: bool = True
    ) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state dictionary
            valid_actions: List of valid action indices
            training: Whether in training mode
        
        Returns:
            Selected action index
        """
        if not valid_actions:
            return 0  # Default action
        
        # Epsilon-greedy exploration
        if training and random.random() < self.epsilon:
            return random.choice(valid_actions)
        
        # Greedy action selection
        graph_data, vehicle_state, global_state = self._prepare_state(state)
        
        with torch.no_grad():
            q_values = self.q_network(graph_data, vehicle_state, global_state)
            # q_values: [1, num_actions, num_objectives]
            
            # Scalarize with preference
            preference_tensor = torch.tensor(
                self.preference, dtype=torch.float32
            ).to(self.device)
            
            scalar_q = torch.sum(q_values * preference_tensor, dim=-1)  # [1, num_actions]
            scalar_q = scalar_q.squeeze(0)  # [num_actions]
            
            # Mask invalid actions
            mask = torch.full((self.num_actions,), float('-inf')).to(self.device)
            for a in valid_actions:
                if a < self.num_actions:
                    mask[a] = 0.0
            
            masked_q = scalar_q + mask
            action = masked_q.argmax().item()
        
        return action
    
    def store_transition(
        self,
        state: Dict,
        action: int,
        reward: RewardComponents,
        next_state: Dict,
        done: bool,
        info: Optional[Dict] = None
    ) -> None:
        """Store transition in replay buffer."""
        transition = Transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            info=info or {}
        )
        self.buffer.push(transition)
    
    def train_step(self, batch_size: int = 64) -> Optional[float]:
        """
        Perform one training step.
        
        Returns:
            Loss value if training occurred, None otherwise
        """
        if len(self.buffer) < batch_size:
            return None
        
        # Sample batch
        transitions, indices, weights = self.buffer.sample(batch_size)
        weights = torch.tensor(weights, dtype=torch.float32).to(self.device)
        
        # Prepare batch data
        batch_q_values = []
        batch_next_q_values = []
        batch_rewards = []
        batch_dones = []
        batch_actions = []
        
        for t in transitions:
            # Current state Q-values
            graph_data, vehicle_state, global_state = self._prepare_state(t.state)
            q_values = self.q_network(graph_data, vehicle_state, global_state)
            batch_q_values.append(q_values)
            
            # Next state Q-values (target network)
            next_graph_data, next_vehicle_state, next_global_state = self._prepare_state(t.next_state)
            with torch.no_grad():
                next_q_values = self.target_network(next_graph_data, next_vehicle_state, next_global_state)
            batch_next_q_values.append(next_q_values)
            
            batch_rewards.append(torch.tensor(t.reward.to_vector(), dtype=torch.float32))
            batch_dones.append(float(t.done))
            batch_actions.append(t.action)
        
        # Stack batch
        q_values = torch.cat(batch_q_values, dim=0)  # [batch, num_actions, num_objectives]
        next_q_values = torch.cat(batch_next_q_values, dim=0)
        rewards = torch.stack(batch_rewards).to(self.device)  # [batch, num_objectives]
        dones = torch.tensor(batch_dones, dtype=torch.float32).to(self.device)
        actions = torch.tensor(batch_actions, dtype=torch.long).to(self.device)
        
        # Get Q-values for taken actions
        action_q_values = q_values[torch.arange(batch_size), actions]  # [batch, num_objectives]
        
        # Compute target Q-values (max over actions, per objective)
        next_max_q = next_q_values.max(dim=1)[0]  # [batch, num_objectives]
        
        # TD target
        gamma = self.config.gamma
        targets = rewards + gamma * (1 - dones.unsqueeze(-1)) * next_max_q
        
        # Compute loss (MSE per objective, weighted sum)
        td_errors = action_q_values - targets.detach()
        loss = (weights.unsqueeze(-1) * td_errors ** 2).mean()
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 10.0)
        self.optimizer.step()
        
        # Update priorities
        priorities = td_errors.abs().mean(dim=-1).detach().cpu().numpy()
        self.buffer.update_priorities(indices, priorities)
        
        # Update target network
        self.training_step += 1
        if self.training_step % self.config.target_update_interval == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        loss_value = loss.item()
        self.losses.append(loss_value)
        
        return loss_value
    
    def train_episode(
        self,
        env,
        max_steps: int = 200
    ) -> Dict[str, Any]:
        """
        Train for one episode.
        
        Returns:
            Episode statistics
        """
        state = env.reset()
        episode_reward = RewardComponents()
        total_loss = 0.0
        num_losses = 0
        
        for step in range(max_steps):
            # Get valid actions
            action_space = env.get_action_space()
            if not action_space:
                break
            
            # Get first vehicle's valid actions
            vehicle_id = list(action_space.keys())[0]
            valid_actions = action_space[vehicle_id]
            
            # Convert to indices
            node_ids = env.city_graph.node_ids
            valid_indices = []
            for action_str in valid_actions:
                if action_str in node_ids:
                    valid_indices.append(node_ids.index(action_str))
            
            if not valid_indices:
                break
            
            # Select and execute action
            action_idx = self.select_action(state, valid_indices, training=True)
            action_str = node_ids[action_idx] if action_idx < len(node_ids) else "DEPOT"
            
            env_action = {vehicle_id: action_str}
            next_state, rewards, terminated, truncated, info = env.step(env_action)
            
            reward = RewardComponents.from_dict(rewards)
            done = terminated or truncated
            
            # Store transition
            self.store_transition(state, action_idx, reward, next_state, done, info)
            
            # Train
            loss = self.train_step(self.config.batch_size)
            if loss is not None:
                total_loss += loss
                num_losses += 1
            
            episode_reward = episode_reward + reward
            state = next_state
            
            if done:
                break
        
        self.episode_rewards.append(episode_reward)
        
        return {
            "episode_reward": episode_reward.to_dict(),
            "scalar_reward": episode_reward.scalarize(dict(zip(
                ["distance_cost", "fuel_emissions", "overflow_penalty", 
                 "material_value_reward", "hazard_priority"],
                self.preference
            ))),
            "avg_loss": total_loss / max(1, num_losses),
            "epsilon": self.epsilon,
            "steps": step + 1
        }
    
    def get_pareto_front(self) -> List[Dict[str, float]]:
        """Get Pareto front from episode rewards."""
        pareto = self.reward_fn.get_pareto_front(self.episode_rewards)
        return [r.to_dict() for r in pareto]
    
    def save(self, path: str) -> None:
        """Save agent state."""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'preference': self.preference,
            'config': self.config
        }, path)
        self.logger.info(f"Agent saved to {path}")
    
    def load(self, path: str) -> None:
        """Load agent state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.training_step = checkpoint['training_step']
        self.preference = checkpoint['preference']
        self.logger.info(f"Agent loaded from {path}")


def create_morl_agent(
    num_actions: int,
    config: Optional[RoutingConfig] = None,
    device: str = "auto"
) -> MORLAgent:
    """Factory function to create MORL agent."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    return MORLAgent(num_actions, config, device)
