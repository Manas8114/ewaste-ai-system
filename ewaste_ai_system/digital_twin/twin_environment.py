"""
Digital Twin Environment for E-Waste AI System.
RL-ready environment for training routing agents.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from enum import Enum
import copy

try:
    import gymnasium as gym
    from gymnasium import spaces
    GYM_AVAILABLE = True
except ImportError:
    try:
        import gym
        from gym import spaces
        GYM_AVAILABLE = True
    except ImportError:
        GYM_AVAILABLE = False

from iot_simulation.smart_bin_simulator import SmartBinSimulator, WasteCategory
from iot_simulation.traffic_simulator import TrafficSimulator
from digital_twin.city_graph import CityGraph, NodeFeatures, EdgeFeatures
from utils.config import get_config, SimulationConfig, RoutingConfig
from utils.logger import get_logger


@dataclass
class VehicleState:
    """State of a collection vehicle."""
    vehicle_id: str
    current_node: str = "DEPOT"
    current_load: float = 0.0
    capacity: float = 500.0
    total_distance: float = 0.0
    total_emissions: float = 0.0
    total_time: float = 0.0
    visited_bins: List[str] = field(default_factory=list)
    is_active: bool = True
    
    @property
    def remaining_capacity(self) -> float:
        return self.capacity - self.current_load
    
    @property
    def load_ratio(self) -> float:
        return self.current_load / self.capacity


class TwinEnvironment:
    """
    Digital Twin simulation environment for RL-based route optimization.
    Implements gym-like interface for compatibility with standard RL libraries.
    """
    
    def __init__(
        self,
        sim_config: Optional[SimulationConfig] = None,
        routing_config: Optional[RoutingConfig] = None,
        random_seed: Optional[int] = None
    ):
        config = get_config()
        self.sim_config = sim_config or config.simulation
        self.routing_config = routing_config or config.routing
        self.logger = get_logger("TwinEnvironment")
        
        self.seed = random_seed if random_seed is not None else self.sim_config.random_seed
        np.random.seed(self.seed)
        
        # Initialize simulators
        self.bin_simulator = SmartBinSimulator(self.sim_config, self.seed)
        self.traffic_simulator = TrafficSimulator(self.sim_config, self.seed)
        self.city_graph = CityGraph(self.seed)
        
        # Environment state
        self.vehicles: Dict[str, VehicleState] = {}
        self.current_step: int = 0
        self.max_steps: int = 200
        self.done: bool = False
        
        # Reward tracking
        self.episode_rewards: Dict[str, float] = {
            "distance_cost": 0.0,
            "fuel_emissions": 0.0,
            "overflow_penalty": 0.0,
            "material_value_reward": 0.0,
            "hazard_priority": 0.0
        }
        
        # Episode statistics
        self.episode_stats: Dict[str, Any] = {}
        
        # Depot location (city center)
        self.depot_position = (40.7128, -74.0060)  # Default NYC
        
        self._initialized = False
    
    def initialize(
        self,
        num_bins: Optional[int] = None,
        num_vehicles: Optional[int] = None,
        center_position: Optional[Tuple[float, float]] = None
    ) -> None:
        """Initialize the environment with bins and vehicles."""
        num_bins = num_bins or self.sim_config.num_bins
        num_vehicles = num_vehicles or self.sim_config.num_vehicles
        
        if center_position:
            self.depot_position = center_position
        
        # Initialize bins
        self.bin_simulator.initialize_bins(
            num_bins=num_bins,
            center_lat=self.depot_position[0],
            center_lon=self.depot_position[1]
        )
        
        # Build traffic network
        node_positions = {"DEPOT": self.depot_position}
        adjacency = {"DEPOT": []}
        
        for bin_id, smart_bin in self.bin_simulator.bins.items():
            pos = smart_bin.location.to_coords()
            node_positions[bin_id] = pos
            adjacency[bin_id] = []
        
        self.traffic_simulator.initialize_network(node_positions, adjacency)
        
        # Initialize vehicles
        for i in range(num_vehicles):
            vehicle_id = f"VEH_{i:02d}"
            self.vehicles[vehicle_id] = VehicleState(
                vehicle_id=vehicle_id,
                capacity=self.routing_config.vehicle_capacity
            )
        
        # Run initial simulation to fill some bins
        self.bin_simulator.simulate_deposits(duration_hours=48)
        
        # Build city graph
        self._build_city_graph()
        
        self._initialized = True
        self.logger.info(f"Environment initialized: {num_bins} bins, {num_vehicles} vehicles")
    
    def _build_city_graph(self) -> None:
        """Build the city graph from current state."""
        readings = self.bin_simulator.get_all_readings()
        
        # Collect traffic data for all possible edges
        traffic_data = {}
        node_ids = ["DEPOT"] + list(self.bin_simulator.bins.keys())
        
        for segment in self.traffic_simulator.segments.values():
            traffic_data[(segment.start_node, segment.end_node)] = {
                "distance_km": segment.distance_km,
                "time_hours": segment.current_travel_time,
                "fuel_liters": segment.fuel_consumption,
                "emissions_kg": segment.emissions_kg,
                "traffic_condition": segment.current_traffic.name_str,
                "road_type": segment.road_type
            }
        
        self.city_graph.build_from_bins_and_traffic(
            bin_readings=readings,
            traffic_data=traffic_data,
            depot_position=self.depot_position,
            k_neighbors=5
        )
    
    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        """
        Reset environment to initial state.
        
        Returns:
            Initial observation
        """
        if seed is not None:
            self.seed = seed
            np.random.seed(seed)
        
        if not self._initialized:
            self.initialize()
        
        # Reset simulators
        self.bin_simulator.reset(self.seed)
        self.traffic_simulator.reset(self.seed)
        
        # Reset vehicles
        for vehicle in self.vehicles.values():
            vehicle.current_node = "DEPOT"
            vehicle.current_load = 0.0
            vehicle.total_distance = 0.0
            vehicle.total_emissions = 0.0
            vehicle.total_time = 0.0
            vehicle.visited_bins = []
            vehicle.is_active = True
        
        # Run initial deposits
        self.bin_simulator.simulate_deposits(duration_hours=np.random.uniform(24, 72))
        self._build_city_graph()
        
        # Reset episode tracking
        self.current_step = 0
        self.done = False
        self.episode_rewards = {k: 0.0 for k in self.episode_rewards}
        self.episode_stats = {}
        
        return self._get_observation()
    
    def step(
        self,
        action: Dict[str, str]
    ) -> Tuple[Dict[str, Any], Dict[str, float], bool, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: Dict mapping vehicle_id to target_bin_id
        
        Returns:
            (observation, reward, terminated, truncated, info)
        """
        if self.done:
            return self._get_observation(), {k: 0.0 for k in self.episode_rewards}, True, False, {}
        
        step_rewards = {
            "distance_cost": 0.0,
            "fuel_emissions": 0.0,
            "overflow_penalty": 0.0,
            "material_value_reward": 0.0,
            "hazard_priority": 0.0
        }
        
        # Process each vehicle action
        for vehicle_id, target_bin in action.items():
            if vehicle_id not in self.vehicles:
                continue
            
            vehicle = self.vehicles[vehicle_id]
            if not vehicle.is_active:
                continue
            
            # Get route cost
            current = vehicle.current_node
            
            if target_bin == "DEPOT":
                # Return to depot
                path, distance = self.city_graph.shortest_path(current, "DEPOT", "distance")
                if path:
                    _, time_cost = self.city_graph.shortest_path(current, "DEPOT", "time")
                    _, emissions = self.city_graph.shortest_path(current, "DEPOT", "emissions")
                    
                    vehicle.total_distance += distance
                    vehicle.total_time += time_cost
                    vehicle.total_emissions += emissions
                    vehicle.current_node = "DEPOT"
                    vehicle.current_load = 0.0
                    
                    step_rewards["distance_cost"] -= distance * 0.5
                    step_rewards["fuel_emissions"] -= emissions * 0.3
                continue
            
            # Move to target bin
            if target_bin not in self.city_graph.node_ids:
                continue
            
            path, distance = self.city_graph.shortest_path(current, target_bin, "distance")
            
            if not path:
                continue
            
            _, time_cost = self.city_graph.shortest_path(current, target_bin, "time")
            _, emissions = self.city_graph.shortest_path(current, target_bin, "emissions")
            
            # Update vehicle state
            vehicle.total_distance += distance
            vehicle.total_time += time_cost
            vehicle.total_emissions += emissions
            vehicle.current_node = target_bin
            
            # Costs
            step_rewards["distance_cost"] -= distance * 0.5
            step_rewards["fuel_emissions"] -= emissions * 0.3
            
            # Collect from bin
            if target_bin in self.bin_simulator.bins:
                smart_bin = self.bin_simulator.bins[target_bin]
                
                # Check overflow penalty (was it overflowing?)
                if smart_bin.is_overflowing:
                    step_rewards["overflow_penalty"] -= 5.0
                
                # Hazard priority bonus
                step_rewards["hazard_priority"] += smart_bin.average_hazard * 2.0
                
                # Material value reward
                step_rewards["material_value_reward"] += smart_bin.total_value * 0.1
                
                # Collect waste
                collected_weight = smart_bin.current_fill
                if collected_weight <= vehicle.remaining_capacity:
                    self.bin_simulator.empty_bin(target_bin)
                    vehicle.current_load += collected_weight
                    vehicle.visited_bins.append(target_bin)
                else:
                    # Partial collection
                    partial = vehicle.remaining_capacity
                    vehicle.current_load = vehicle.capacity
                    vehicle.visited_bins.append(target_bin)
                    step_rewards["material_value_reward"] *= (partial / collected_weight)
        
        # Advance simulation
        self.bin_simulator.simulate_deposits(duration_hours=1.0)
        self.traffic_simulator.step(hours=1.0)
        self._update_graph_features()
        
        # Check for overflows
        for bin_id, smart_bin in self.bin_simulator.bins.items():
            if smart_bin.is_overflowing:
                step_rewards["overflow_penalty"] -= 2.0
        
        # Aggregate rewards
        for key in step_rewards:
            self.episode_rewards[key] += step_rewards[key]
        
        self.current_step += 1
        
        # Check termination
        terminated = self._check_termination()
        truncated = self.current_step >= self.max_steps
        self.done = terminated or truncated
        
        info = {
            "step": self.current_step,
            "vehicles": {vid: {"load": v.current_load, "node": v.current_node} 
                        for vid, v in self.vehicles.items()},
            "overflowing_bins": len(self.bin_simulator.get_priority_bins(threshold=0.9))
        }
        
        return self._get_observation(), step_rewards, terminated, truncated, info
    
    def _update_graph_features(self) -> None:
        """Update graph node features from current bin states."""
        readings = self.bin_simulator.get_all_readings()
        for reading in readings:
            bin_id = reading["bin_id"]
            features = NodeFeatures.from_bin_reading(reading)
            self.city_graph.update_node_features(bin_id, features)
    
    def _get_observation(self) -> Dict[str, Any]:
        """Get current observation."""
        # Graph data for GNN
        pyg_data = self.city_graph.to_pyg_data()
        
        # Vehicle states
        vehicle_states = {}
        for vid, vehicle in self.vehicles.items():
            vehicle_states[vid] = {
                "current_node": vehicle.current_node,
                "load_ratio": vehicle.load_ratio,
                "remaining_capacity": vehicle.remaining_capacity,
                "is_active": vehicle.is_active
            }
        
        # Bin priorities
        priority_bins = self.bin_simulator.get_priority_bins(threshold=0.7, max_bins=20)
        
        # Global state
        global_state = {
            "step": self.current_step,
            "hour_of_day": self.bin_simulator.current_time.hour,
            "day_of_week": self.bin_simulator.current_time.weekday(),
            "traffic_state": self.traffic_simulator.get_network_state()
        }
        
        return {
            "graph_data": pyg_data,
            "vehicles": vehicle_states,
            "priority_bins": priority_bins,
            "global_state": global_state
        }
    
    def _check_termination(self) -> bool:
        """Check if episode should terminate."""
        # All bins below threshold
        priority_bins = self.bin_simulator.get_priority_bins(threshold=0.7)
        if len(priority_bins) == 0:
            # All vehicles back at depot
            all_at_depot = all(v.current_node == "DEPOT" for v in self.vehicles.values())
            if all_at_depot:
                return True
        
        # No active vehicles
        if not any(v.is_active for v in self.vehicles.values()):
            return True
        
        return False
    
    def get_action_space(self) -> Dict[str, List[str]]:
        """Get valid actions for each vehicle."""
        action_space = {}
        
        for vid, vehicle in self.vehicles.items():
            if not vehicle.is_active:
                action_space[vid] = []
                continue
            
            valid_actions = ["DEPOT"]
            
            # Can visit bins with remaining capacity
            for bin_id in self.city_graph.node_ids:
                if bin_id == "DEPOT":
                    continue
                if bin_id in vehicle.visited_bins:
                    continue
                
                # Check if path exists
                path, _ = self.city_graph.shortest_path(vehicle.current_node, bin_id)
                if path:
                    valid_actions.append(bin_id)
            
            action_space[vid] = valid_actions
        
        return action_space
    
    def get_pareto_metrics(self) -> Dict[str, float]:
        """Get multi-objective metrics for Pareto analysis."""
        total_distance = sum(v.total_distance for v in self.vehicles.values())
        total_emissions = sum(v.total_emissions for v in self.vehicles.values())
        total_collected = sum(len(v.visited_bins) for v in self.vehicles.values())
        
        # Calculate total value recovered (material_value_reward is positive, scale back)
        value_recovered = self.episode_rewards["material_value_reward"] * 10  # Undo 0.1 scaling
        
        return {
            "total_distance_km": total_distance,
            "total_emissions_kg": total_emissions,
            "bins_collected": total_collected,
            "overflow_count": abs(self.episode_rewards["overflow_penalty"]) / 2.0,
            "value_recovered_usd": value_recovered
        }
    
    def render(self, mode: str = "text") -> Optional[str]:
        """Render current state."""
        if mode == "text":
            lines = [
                f"Step: {self.current_step}/{self.max_steps}",
                f"Time: {self.bin_simulator.current_time}",
                "",
                "Vehicles:"
            ]
            
            for vid, vehicle in self.vehicles.items():
                lines.append(
                    f"  {vid}: node={vehicle.current_node}, "
                    f"load={vehicle.load_ratio:.1%}, "
                    f"visited={len(vehicle.visited_bins)}"
                )
            
            lines.append("")
            priority = self.bin_simulator.get_priority_bins(threshold=0.7)
            lines.append(f"Priority bins ({len(priority)}): {priority[:5]}...")
            
            return "\n".join(lines)
        
        return None
    
    def get_state_for_gnn(self):
        """Get state formatted for GNN input."""
        return self.city_graph.to_pyg_data()
    
    def close(self) -> None:
        """Clean up resources."""
        pass


class GymTwinEnvironment:
    """
    Gym-compatible wrapper for TwinEnvironment.
    Provides standard gym interface for use with Stable-Baselines3.
    """
    
    def __init__(
        self,
        sim_config: Optional[SimulationConfig] = None,
        routing_config: Optional[RoutingConfig] = None,
        random_seed: Optional[int] = None,
        single_vehicle: bool = True
    ):
        if not GYM_AVAILABLE:
            raise ImportError("gym or gymnasium package required")
        
        self.env = TwinEnvironment(sim_config, routing_config, random_seed)
        self.single_vehicle = single_vehicle
        
        # Will be set after initialization
        self.observation_space = None
        self.action_space = None
        self._setup_spaces()
    
    def _setup_spaces(self) -> None:
        """Setup gym observation and action spaces."""
        # For simplicity, use discrete action space (bin index)
        # and flat observation space
        
        config = get_config()
        num_bins = config.simulation.num_bins + 1  # +1 for depot
        node_feature_dim = NodeFeatures.feature_dim()
        
        # Observation: flattened node features + vehicle state
        obs_dim = num_bins * node_feature_dim + 4  # +4 for vehicle state
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )
        
        # Action: choose which bin to visit (0 = depot)
        self.action_space = spaces.Discrete(num_bins)
    
    def reset(self, seed: Optional[int] = None, **kwargs):
        """Reset environment."""
        obs = self.env.reset(seed)
        return self._flatten_observation(obs), {}
    
    def step(self, action: int):
        """Execute action."""
        # Convert discrete action to environment action
        node_ids = self.env.city_graph.node_ids
        if action < len(node_ids):
            target = node_ids[action]
        else:
            target = "DEPOT"
        
        # For single vehicle mode, use first vehicle
        vehicle_id = list(self.env.vehicles.keys())[0]
        env_action = {vehicle_id: target}
        
        obs, rewards, terminated, truncated, info = self.env.step(env_action)
        
        # Scalarize reward
        scalar_reward = self._scalarize_reward(rewards)
        
        return self._flatten_observation(obs), scalar_reward, terminated, truncated, info
    
    def _flatten_observation(self, obs: Dict) -> np.ndarray:
        """Flatten observation to numpy array."""
        graph_data = obs.get("graph_data")
        
        if graph_data is not None and hasattr(graph_data, 'x'):
            node_features = graph_data.x.cpu().numpy().flatten()
        else:
            # Fallback
            node_features = np.zeros(
                (get_config().simulation.num_bins + 1) * NodeFeatures.feature_dim()
            )
        
        # Vehicle state
        vehicles = obs.get("vehicles", {})
        if vehicles:
            vid = list(vehicles.keys())[0]
            v_state = vehicles[vid]
            vehicle_features = np.array([
                v_state.get("load_ratio", 0.0),
                v_state.get("remaining_capacity", 500.0) / 500.0,
                float(v_state.get("is_active", True)),
                obs.get("global_state", {}).get("hour_of_day", 12) / 24.0
            ])
        else:
            vehicle_features = np.zeros(4)
        
        return np.concatenate([node_features, vehicle_features]).astype(np.float32)
    
    def _scalarize_reward(self, rewards: Dict[str, float]) -> float:
        """Scalarize multi-objective rewards."""
        weights = self.env.routing_config.objective_weights
        
        total = 0.0
        for key, value in rewards.items():
            weight = weights.get(key, 0.2)
            total += weight * value
        
        return total
    
    def render(self, mode: str = "text"):
        return self.env.render(mode)
    
    def close(self):
        self.env.close()
