"""
City Graph module for E-Waste AI System.
Represents the urban environment as a graph for GNN-based routing.
"""

import numpy as np
import networkx as nx
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import json

try:
    import torch
    from torch_geometric.data import Data
    from torch_geometric.utils import from_networkx
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False

from utils.config import get_config
from utils.logger import get_logger


@dataclass
class NodeFeatures:
    """Feature vector for a graph node (bin location)."""
    fill_level: float = 0.0
    hours_since_emptied: float = 0.0
    estimated_value: float = 0.0
    hazard_score: float = 0.0
    is_overflow_risk: bool = False
    latitude: float = 0.0
    longitude: float = 0.0
    location_type_residential: bool = False
    location_type_commercial: bool = False
    location_type_industrial: bool = False
    
    def to_vector(self) -> np.ndarray:
        """Convert to feature vector."""
        return np.array([
            self.fill_level,
            self.hours_since_emptied / 168.0,  # Normalize to week
            self.estimated_value / 100.0,  # Normalize
            self.hazard_score,
            float(self.is_overflow_risk),
            self.latitude,
            self.longitude,
            float(self.location_type_residential),
            float(self.location_type_commercial),
            float(self.location_type_industrial)
        ], dtype=np.float32)
    
    @classmethod
    def from_bin_reading(cls, reading: Dict) -> "NodeFeatures":
        """Create from smart bin sensor reading."""
        loc_type = reading.get("location", {}).get("location_type", "residential")
        return cls(
            fill_level=reading.get("fill_level", 0.0),
            hours_since_emptied=reading.get("hours_since_emptied", 0.0),
            estimated_value=reading.get("estimated_value_usd", 0.0),
            hazard_score=reading.get("hazard_score", 0.0),
            is_overflow_risk=reading.get("is_overflow_risk", False),
            latitude=reading.get("location", {}).get("latitude", 0.0),
            longitude=reading.get("location", {}).get("longitude", 0.0),
            location_type_residential=(loc_type == "residential"),
            location_type_commercial=(loc_type == "commercial"),
            location_type_industrial=(loc_type == "industrial")
        )
    
    @staticmethod
    def feature_dim() -> int:
        return 10


@dataclass
class EdgeFeatures:
    """Feature vector for a graph edge (road segment)."""
    distance_km: float = 0.0
    travel_time_hours: float = 0.0
    traffic_congestion: float = 0.0
    fuel_consumption: float = 0.0
    emissions_kg: float = 0.0
    is_highway: bool = False
    is_urban: bool = False
    is_residential: bool = False
    
    def to_vector(self) -> np.ndarray:
        """Convert to feature vector."""
        return np.array([
            self.distance_km / 10.0,  # Normalize
            self.travel_time_hours,
            self.traffic_congestion,
            self.fuel_consumption,
            self.emissions_kg / 5.0,  # Normalize
            float(self.is_highway),
            float(self.is_urban),
            float(self.is_residential)
        ], dtype=np.float32)
    
    @classmethod
    def from_traffic_data(cls, data: Dict) -> "EdgeFeatures":
        """Create from traffic simulator data."""
        traffic_cond = data.get("traffic_condition", "free_flow")
        congestion_map = {
            "free_flow": 0.0, "light": 0.2, "moderate": 0.4,
            "heavy": 0.6, "congested": 0.8, "gridlock": 1.0
        }
        road_type = data.get("road_type", "urban")
        
        return cls(
            distance_km=data.get("distance_km", 0.0),
            travel_time_hours=data.get("time_hours", 0.0),
            traffic_congestion=congestion_map.get(traffic_cond, 0.5),
            fuel_consumption=data.get("fuel_liters", 0.0),
            emissions_kg=data.get("emissions_kg", 0.0),
            is_highway=(road_type == "highway"),
            is_urban=(road_type == "urban"),
            is_residential=(road_type == "residential")
        )
    
    @staticmethod
    def feature_dim() -> int:
        return 8


class CityGraph:
    """
    Graph representation of city for GNN-based routing.
    Nodes represent bin locations, edges represent road connections.
    """
    
    def __init__(self, random_seed: Optional[int] = None):
        self.logger = get_logger("CityGraph")
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        self.graph = nx.DiGraph()
        self.depot_node: Optional[str] = None
        
        # Node and edge feature caches
        self._node_features: Dict[str, NodeFeatures] = {}
        self._edge_features: Dict[Tuple[str, str], EdgeFeatures] = {}
    
    @property
    def num_nodes(self) -> int:
        return self.graph.number_of_nodes()
    
    @property
    def num_edges(self) -> int:
        return self.graph.number_of_edges()
    
    @property
    def node_ids(self) -> List[str]:
        return list(self.graph.nodes())
    
    def add_node(
        self,
        node_id: str,
        position: Tuple[float, float],
        features: Optional[NodeFeatures] = None,
        is_depot: bool = False,
        **attrs
    ) -> None:
        """Add a node to the graph."""
        self.graph.add_node(
            node_id,
            pos=position,
            is_depot=is_depot,
            **attrs
        )
        
        if features is not None:
            self._node_features[node_id] = features
        else:
            self._node_features[node_id] = NodeFeatures(
                latitude=position[0],
                longitude=position[1]
            )
        
        if is_depot:
            self.depot_node = node_id
    
    def add_edge(
        self,
        from_node: str,
        to_node: str,
        features: Optional[EdgeFeatures] = None,
        bidirectional: bool = True,
        **attrs
    ) -> None:
        """Add an edge (road connection) to the graph."""
        if from_node not in self.graph or to_node not in self.graph:
            self.logger.warning(f"Node not found: {from_node} or {to_node}")
            return
        
        # Calculate distance if not provided
        if features is None:
            pos1 = self.graph.nodes[from_node]['pos']
            pos2 = self.graph.nodes[to_node]['pos']
            distance = self._haversine(pos1, pos2)
            features = EdgeFeatures(
                distance_km=distance,
                travel_time_hours=distance / 40.0  # Assume 40 km/h
            )
        
        self.graph.add_edge(from_node, to_node, **attrs)
        self._edge_features[(from_node, to_node)] = features
        
        if bidirectional:
            self.graph.add_edge(to_node, from_node, **attrs)
            self._edge_features[(to_node, from_node)] = features
    
    def _haversine(self, pos1: Tuple[float, float], pos2: Tuple[float, float]) -> float:
        """Calculate haversine distance in km."""
        R = 6371
        lat1, lon1 = np.radians(pos1)
        lat2, lon2 = np.radians(pos2)
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        
        return R * c
    
    def update_node_features(self, node_id: str, features: NodeFeatures) -> None:
        """Update features for a node."""
        if node_id in self.graph:
            self._node_features[node_id] = features
    
    def update_edge_features(
        self,
        from_node: str,
        to_node: str,
        features: EdgeFeatures
    ) -> None:
        """Update features for an edge."""
        if self.graph.has_edge(from_node, to_node):
            self._edge_features[(from_node, to_node)] = features
    
    def get_node_features(self, node_id: str) -> Optional[NodeFeatures]:
        """Get features for a node."""
        return self._node_features.get(node_id)
    
    def get_edge_features(self, from_node: str, to_node: str) -> Optional[EdgeFeatures]:
        """Get features for an edge."""
        return self._edge_features.get((from_node, to_node))
    
    def build_from_bins_and_traffic(
        self,
        bin_readings: List[Dict],
        traffic_data: Dict[Tuple[str, str], Dict],
        depot_position: Tuple[float, float],
        k_neighbors: int = 5
    ) -> None:
        """
        Build graph from bin readings and traffic data.
        
        Args:
            bin_readings: List of sensor readings from smart bins
            traffic_data: Dict mapping (from, to) tuples to travel cost dicts
            depot_position: (lat, lon) of the depot
            k_neighbors: Number of nearest neighbors to connect
        """
        # Add depot
        self.add_node(
            "DEPOT",
            depot_position,
            is_depot=True
        )
        
        # Add bin nodes
        positions = {}
        for reading in bin_readings:
            bin_id = reading["bin_id"]
            lat = reading["location"]["latitude"]
            lon = reading["location"]["longitude"]
            
            features = NodeFeatures.from_bin_reading(reading)
            self.add_node(bin_id, (lat, lon), features)
            positions[bin_id] = (lat, lon)
        
        positions["DEPOT"] = depot_position
        
        # Connect k-nearest neighbors
        node_ids = list(positions.keys())
        for i, node_i in enumerate(node_ids):
            pos_i = positions[node_i]
            
            # Calculate distances to all other nodes
            distances = []
            for j, node_j in enumerate(node_ids):
                if i != j:
                    dist = self._haversine(pos_i, positions[node_j])
                    distances.append((node_j, dist))
            
            # Sort and connect k nearest
            distances.sort(key=lambda x: x[1])
            for node_j, dist in distances[:k_neighbors]:
                # Get traffic features if available
                if (node_i, node_j) in traffic_data:
                    edge_features = EdgeFeatures.from_traffic_data(traffic_data[(node_i, node_j)])
                else:
                    edge_features = EdgeFeatures(
                        distance_km=dist,
                        travel_time_hours=dist / 40.0
                    )
                
                self.add_edge(node_i, node_j, edge_features, bidirectional=True)
        
        self.logger.info(f"Built graph with {self.num_nodes} nodes and {self.num_edges} edges")
    
    def to_pyg_data(self, device: str = "cpu") -> Optional[Any]:
        """
        Convert to PyTorch Geometric Data object.
        
        Returns:
            PyG Data object with node and edge features
        """
        if not TORCH_GEOMETRIC_AVAILABLE:
            self.logger.warning("PyTorch Geometric not available")
            return None
        
        # Build node feature matrix
        node_list = list(self.graph.nodes())
        node_to_idx = {n: i for i, n in enumerate(node_list)}
        
        x = np.zeros((len(node_list), NodeFeatures.feature_dim()), dtype=np.float32)
        for i, node_id in enumerate(node_list):
            if node_id in self._node_features:
                x[i] = self._node_features[node_id].to_vector()
        
        # Build edge index and edge features
        edge_index = []
        edge_attr = []
        
        for (from_node, to_node) in self.graph.edges():
            from_idx = node_to_idx[from_node]
            to_idx = node_to_idx[to_node]
            edge_index.append([from_idx, to_idx])
            
            if (from_node, to_node) in self._edge_features:
                edge_attr.append(self._edge_features[(from_node, to_node)].to_vector())
            else:
                edge_attr.append(np.zeros(EdgeFeatures.feature_dim(), dtype=np.float32))
        
        # Handle empty edge case
        if len(edge_index) == 0:
            edge_index = np.zeros((2, 0), dtype=np.int64)
            edge_attr = np.zeros((0, EdgeFeatures.feature_dim()), dtype=np.float32)
        else:
            edge_index = np.array(edge_index).T
            edge_attr = np.array(edge_attr)
        
        # Create PyG Data
        data = Data(
            x=torch.tensor(x, dtype=torch.float).to(device),
            edge_index=torch.tensor(edge_index, dtype=torch.long).to(device),
            edge_attr=torch.tensor(edge_attr, dtype=torch.float).to(device)
        )
        
        # Store node mapping
        data.node_mapping = node_to_idx
        data.idx_to_node = {v: k for k, v in node_to_idx.items()}
        
        return data
    
    def get_adjacency_matrix(self) -> np.ndarray:
        """Get adjacency matrix."""
        return nx.to_numpy_array(self.graph)
    
    def get_distance_matrix(self) -> np.ndarray:
        """Get distance matrix between all nodes."""
        node_list = list(self.graph.nodes())
        n = len(node_list)
        dist_matrix = np.full((n, n), np.inf)
        
        for i, node_i in enumerate(node_list):
            dist_matrix[i, i] = 0
            for j, node_j in enumerate(node_list):
                if self.graph.has_edge(node_i, node_j):
                    edge_feats = self._edge_features.get((node_i, node_j))
                    if edge_feats:
                        dist_matrix[i, j] = edge_feats.distance_km
        
        return dist_matrix
    
    def shortest_path(
        self,
        from_node: str,
        to_node: str,
        weight: str = "distance"
    ) -> Tuple[List[str], float]:
        """
        Find shortest path between nodes.
        
        Args:
            from_node: Starting node
            to_node: Target node  
            weight: "distance", "time", or "emissions"
        
        Returns:
            (path, cost) tuple
        """
        try:
            # Create weight function
            def get_weight(u, v, d):
                edge_feats = self._edge_features.get((u, v))
                if edge_feats is None:
                    return 1.0
                if weight == "time":
                    return edge_feats.travel_time_hours
                elif weight == "emissions":
                    return edge_feats.emissions_kg
                else:
                    return edge_feats.distance_km
            
            path = nx.dijkstra_path(self.graph, from_node, to_node, weight=get_weight)
            cost = nx.dijkstra_path_length(self.graph, from_node, to_node, weight=get_weight)
            
            return path, cost
        
        except nx.NetworkXNoPath:
            return [], float('inf')
    
    def get_subgraph(self, node_ids: List[str]) -> "CityGraph":
        """Extract a subgraph containing only specified nodes."""
        subgraph = CityGraph()
        
        for node_id in node_ids:
            if node_id in self.graph:
                pos = self.graph.nodes[node_id].get('pos', (0, 0))
                features = self._node_features.get(node_id)
                is_depot = self.graph.nodes[node_id].get('is_depot', False)
                subgraph.add_node(node_id, pos, features, is_depot)
        
        for (from_node, to_node) in self.graph.edges():
            if from_node in node_ids and to_node in node_ids:
                features = self._edge_features.get((from_node, to_node))
                subgraph.add_edge(from_node, to_node, features, bidirectional=False)
        
        return subgraph
    
    def save(self, path: str) -> None:
        """Save graph to file."""
        data = {
            "nodes": {},
            "edges": [],
            "depot": self.depot_node
        }
        
        for node_id in self.graph.nodes():
            data["nodes"][node_id] = {
                "pos": list(self.graph.nodes[node_id].get('pos', (0, 0))),
                "features": self._node_features.get(node_id, NodeFeatures()).to_vector().tolist(),
                "is_depot": self.graph.nodes[node_id].get('is_depot', False)
            }
        
        for (from_node, to_node) in self.graph.edges():
            edge_feats = self._edge_features.get((from_node, to_node), EdgeFeatures())
            data["edges"].append({
                "from": from_node,
                "to": to_node,
                "features": edge_feats.to_vector().tolist()
            })
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> "CityGraph":
        """Load graph from file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        graph = cls()
        
        for node_id, node_data in data["nodes"].items():
            pos = tuple(node_data["pos"])
            graph.add_node(node_id, pos, is_depot=node_data.get("is_depot", False))
        
        for edge_data in data["edges"]:
            graph.add_edge(edge_data["from"], edge_data["to"], bidirectional=False)
        
        graph.depot_node = data.get("depot")
        
        return graph
