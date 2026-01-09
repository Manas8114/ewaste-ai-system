"""
GNN Encoder module for E-Waste AI System.
Graph Neural Network encoders for learning node embeddings from city graph.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List

try:
    from torch_geometric.nn import (
        SAGEConv, GATConv, GCNConv,
        global_mean_pool, global_max_pool, global_add_pool
    )
    from torch_geometric.data import Data, Batch
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False

from utils.config import get_config, RoutingConfig
from utils.logger import get_logger


class GraphSAGEEncoder(nn.Module):
    """
    GraphSAGE-based encoder for learning node embeddings.
    Aggregates neighborhood information for each node.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
        aggregator: str = "mean"
    ):
        super().__init__()
        
        if not PYG_AVAILABLE:
            raise ImportError("PyTorch Geometric required for GNN encoder")
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        # Build layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        # Input layer
        self.convs.append(SAGEConv(input_dim, hidden_dim, aggr=aggregator))
        self.norms.append(nn.LayerNorm(hidden_dim))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim, aggr=aggregator))
            self.norms.append(nn.LayerNorm(hidden_dim))
        
        # Output layer
        self.convs.append(SAGEConv(hidden_dim, output_dim, aggr=aggregator))
        self.norms.append(nn.LayerNorm(output_dim))
        
        # Edge feature projection
        self.edge_mlp = nn.Sequential(
            nn.Linear(8, hidden_dim),  # EdgeFeatures dim
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Node features [N, input_dim]
            edge_index: Edge indices [2, E]
            edge_attr: Edge features [E, edge_dim] (optional)
            batch: Batch assignment for nodes
        
        Returns:
            Node embeddings [N, output_dim]
        """
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = conv(x, edge_index)
            x = norm(x)
            
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        return x
    
    def get_graph_embedding(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        pooling: str = "mean"
    ) -> torch.Tensor:
        """Get graph-level embedding by pooling node embeddings."""
        node_embeddings = self.forward(x, edge_index, batch=batch)
        
        if batch is None:
            # Single graph
            if pooling == "mean":
                return node_embeddings.mean(dim=0, keepdim=True)
            elif pooling == "max":
                return node_embeddings.max(dim=0, keepdim=True)[0]
            else:
                return node_embeddings.sum(dim=0, keepdim=True)
        else:
            # Batched graphs
            if pooling == "mean":
                return global_mean_pool(node_embeddings, batch)
            elif pooling == "max":
                return global_max_pool(node_embeddings, batch)
            else:
                return global_add_pool(node_embeddings, batch)


class GATEncoder(nn.Module):
    """
    Graph Attention Network encoder.
    Uses attention mechanism to weight neighbor contributions.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        if not PYG_AVAILABLE:
            raise ImportError("PyTorch Geometric required for GNN encoder")
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        # Input layer
        self.convs.append(GATConv(
            input_dim, hidden_dim // num_heads,
            heads=num_heads, dropout=dropout
        ))
        self.norms.append(nn.LayerNorm(hidden_dim))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(
                hidden_dim, hidden_dim // num_heads,
                heads=num_heads, dropout=dropout
            ))
            self.norms.append(nn.LayerNorm(hidden_dim))
        
        # Output layer (single head)
        self.convs.append(GATConv(
            hidden_dim, output_dim,
            heads=1, concat=False, dropout=dropout
        ))
        self.norms.append(nn.LayerNorm(output_dim))
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> torch.Tensor:
        """Forward pass with optional attention weights."""
        attention_weights = []
        
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if return_attention:
                x, (edge_idx, attn) = conv(x, edge_index, return_attention_weights=True)
                attention_weights.append(attn)
            else:
                x = conv(x, edge_index)
            
            x = norm(x)
            
            if i < len(self.convs) - 1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        if return_attention:
            return x, attention_weights
        return x
    
    def get_attention_weights(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor
    ) -> List[torch.Tensor]:
        """Get attention weights for explainability."""
        _, attention_weights = self.forward(x, edge_index, return_attention=True)
        return attention_weights


class GCNEncoder(nn.Module):
    """
    Graph Convolutional Network encoder.
    Simple and efficient spectral-based convolution.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()
        
        if not PYG_AVAILABLE:
            raise ImportError("PyTorch Geometric required for GNN encoder")
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        self.convs.append(GCNConv(input_dim, hidden_dim))
        self.norms.append(nn.LayerNorm(hidden_dim))
        
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))
        
        self.convs.append(GCNConv(hidden_dim, output_dim))
        self.norms.append(nn.LayerNorm(output_dim))
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = conv(x, edge_index)
            x = norm(x)
            
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        return x


class RoutingGNNEncoder(nn.Module):
    """
    Complete GNN encoder for routing with vehicle state integration.
    Combines graph embeddings with vehicle/global state.
    """
    
    def __init__(
        self,
        node_input_dim: int = 10,
        edge_input_dim: int = 8,
        hidden_dim: int = 128,
        output_dim: int = 64,
        num_gnn_layers: int = 3,
        gnn_type: str = "graphsage",
        vehicle_state_dim: int = 4,
        global_state_dim: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Select GNN backbone
        gnn_classes = {
            "graphsage": GraphSAGEEncoder,
            "gat": GATEncoder,
            "gcn": GCNEncoder
        }
        
        GNNClass = gnn_classes.get(gnn_type.lower(), GraphSAGEEncoder)
        
        self.gnn = GNNClass(
            input_dim=node_input_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            num_layers=num_gnn_layers,
            dropout=dropout
        )
        
        # Vehicle state encoder
        self.vehicle_encoder = nn.Sequential(
            nn.Linear(vehicle_state_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2)
        )
        
        # Global state encoder
        self.global_encoder = nn.Sequential(
            nn.Linear(global_state_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2)
        )
        
        # Combined projection
        self.combined_proj = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2 + hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(
        self,
        graph_data: Data,
        vehicle_state: torch.Tensor,
        global_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            graph_data: PyG Data object with x, edge_index, edge_attr
            vehicle_state: Vehicle state tensor [batch, vehicle_state_dim]
            global_state: Global state tensor [batch, global_state_dim]
        
        Returns:
            (node_embeddings, combined_embedding)
        """
        # GNN encoding
        node_embeddings = self.gnn(
            graph_data.x,
            graph_data.edge_index,
            graph_data.edge_attr if hasattr(graph_data, 'edge_attr') else None
        )
        
        # Graph-level embedding
        if hasattr(graph_data, 'batch') and graph_data.batch is not None:
            graph_embedding = global_mean_pool(node_embeddings, graph_data.batch)
        else:
            graph_embedding = node_embeddings.mean(dim=0, keepdim=True)
        
        # Encode vehicle and global state
        vehicle_embedding = self.vehicle_encoder(vehicle_state)
        global_embedding = self.global_encoder(global_state)
        
        # Combine all embeddings
        combined = torch.cat([
            graph_embedding,
            vehicle_embedding,
            global_embedding
        ], dim=-1)
        
        combined_embedding = self.combined_proj(combined)
        
        return node_embeddings, combined_embedding
    
    def get_node_scores(
        self,
        graph_data: Data,
        vehicle_state: torch.Tensor,
        global_state: torch.Tensor
    ) -> torch.Tensor:
        """
        Get action scores for each node (bin selection).
        
        Returns:
            Scores for each node [num_nodes]
        """
        node_embeddings, combined = self.forward(graph_data, vehicle_state, global_state)
        
        # Score each node based on similarity to combined embedding
        scores = torch.matmul(node_embeddings, combined.squeeze().unsqueeze(-1)).squeeze(-1)
        
        return scores


def create_gnn_encoder(config: Optional[RoutingConfig] = None) -> RoutingGNNEncoder:
    """Factory function to create GNN encoder from config."""
    config = config or get_config().routing
    
    return RoutingGNNEncoder(
        node_input_dim=10,  # NodeFeatures dimension
        edge_input_dim=8,   # EdgeFeatures dimension
        hidden_dim=config.gnn_hidden_dim,
        output_dim=config.gnn_hidden_dim // 2,
        num_gnn_layers=config.gnn_num_layers,
        gnn_type=config.gnn_type,
        dropout=config.gnn_dropout
    )
