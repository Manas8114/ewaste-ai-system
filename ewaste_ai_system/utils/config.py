"""
Configuration module for E-Waste AI System.
Centralized configuration management with environment-based overrides.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pathlib import Path
import yaml
import json


@dataclass
class PathConfig:
    """File system paths configuration."""
    root: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent)
    data_raw: Path = field(init=False)
    data_processed: Path = field(init=False)
    data_synthetic: Path = field(init=False)
    models: Path = field(init=False)
    logs: Path = field(init=False)
    experiments: Path = field(init=False)
    
    def __post_init__(self):
        self.data_raw = self.root / "data" / "raw"
        self.data_processed = self.root / "data" / "processed"
        self.data_synthetic = self.root / "data" / "synthetic"
        self.models = self.root / "models"
        self.logs = self.root / "logs"
        self.experiments = self.root / "experiments"
        
        # Create directories if they don't exist
        for path in [self.data_raw, self.data_processed, self.data_synthetic,
                     self.models, self.logs, self.experiments]:
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class SimulationConfig:
    """Digital twin simulation parameters."""
    num_bins: int = 50
    num_vehicles: int = 5
    grid_size: tuple = (10, 10)
    simulation_days: int = 30
    time_steps_per_day: int = 24
    random_seed: int = 42
    
    # Bin parameters
    bin_capacity: float = 100.0  # kg
    fill_rate_mean: float = 5.0  # kg per hour
    fill_rate_std: float = 2.0
    overflow_threshold: float = 0.9
    
    # Traffic parameters
    base_traffic_factor: float = 1.0
    peak_traffic_multiplier: float = 2.5
    peak_hours: List[int] = field(default_factory=lambda: [8, 9, 17, 18, 19])


@dataclass 
class RoutingConfig:
    """GNN-MORL routing configuration."""
    # GNN parameters
    gnn_type: str = "graphsage"  # graphsage, gat, gcn
    gnn_hidden_dim: int = 128
    gnn_num_layers: int = 3
    gnn_dropout: float = 0.1
    
    # MORL parameters
    num_objectives: int = 5
    objective_weights: Dict[str, float] = field(default_factory=lambda: {
        "distance_cost": 0.25,
        "fuel_emissions": 0.20,
        "overflow_penalty": 0.25,
        "material_value_reward": 0.20,
        "hazard_priority": 0.10
    })
    
    # Training parameters
    learning_rate: float = 3e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_size: int = 100000
    exploration_fraction: float = 0.2
    target_update_interval: int = 1000
    train_episodes: int = 5000
    
    # Vehicle parameters
    vehicle_capacity: float = 500.0  # kg
    fuel_consumption_rate: float = 0.1  # L/km
    emission_factor: float = 2.31  # kg CO2 per L


@dataclass
class SortingConfig:
    """Multi-task YOLOv8 sorting configuration."""
    # Model parameters
    model_size: str = "yolo11m"  # Updated to YOLO11  # yolov8n, yolov8s, yolov8m, yolov8l
    input_size: int = 640
    num_classes: int = 15  # E-waste categories
    
    # Multi-task heads
    enable_value_head: bool = True
    enable_hazard_head: bool = True
    value_head_hidden: int = 256
    hazard_head_hidden: int = 128
    
    # Training parameters
    learning_rate: float = 1e-3
    weight_decay: float = 5e-4
    epochs: int = 100
    batch_size: int = 16
    
    # Loss weights
    detection_loss_weight: float = 1.0
    value_loss_weight: float = 0.3
    hazard_loss_weight: float = 0.2
    
    # E-waste categories
    categories: List[str] = field(default_factory=lambda: [
        "smartphone", "laptop", "tablet", "monitor", "keyboard",
        "mouse", "printer", "cable", "battery", "charger",
        "pcb", "hard_drive", "ram", "speaker", "other"
    ])
    
    # Economic value ranges (USD per kg)
    value_ranges: Dict[str, tuple] = field(default_factory=lambda: {
        "smartphone": (15.0, 50.0),
        "laptop": (10.0, 40.0),
        "tablet": (12.0, 35.0),
        "pcb": (20.0, 100.0),
        "battery": (5.0, 25.0),
        "cable": (2.0, 8.0),
        "hard_drive": (8.0, 30.0),
        "ram": (15.0, 60.0),
        "monitor": (3.0, 15.0),
        "keyboard": (0.5, 3.0),
        "mouse": (0.5, 2.0),
        "printer": (2.0, 10.0),
        "charger": (1.0, 5.0),
        "speaker": (2.0, 8.0),
        "other": (0.5, 5.0)
    })


@dataclass
class ActiveLearningConfig:
    """Active learning configuration."""
    strategy: str = "uncertainty"  # uncertainty, margin, entropy, random
    initial_labeled_ratio: float = 0.1
    query_batch_size: int = 50
    retrain_interval: int = 100
    uncertainty_threshold: float = 0.7
    max_iterations: int = 20


@dataclass
class ExplainabilityConfig:
    """XAI module configuration."""
    # SHAP parameters
    shap_background_samples: int = 100
    shap_max_display: int = 10
    
    # Grad-CAM parameters
    gradcam_target_layer: str = "backbone.layer4"
    gradcam_colormap: str = "jet"
    
    # Export settings
    export_format: str = "png"  # png, json, both
    export_dpi: int = 150


@dataclass
class ExperimentConfig:
    """MLflow experiment tracking configuration."""
    experiment_name: str = "ewaste_ai_system"
    tracking_uri: str = "mlruns"
    log_models: bool = True
    log_artifacts: bool = True
    autolog: bool = True


@dataclass
class Config:
    """Master configuration container."""
    paths: PathConfig = field(default_factory=PathConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    sorting: SortingConfig = field(default_factory=SortingConfig)
    active_learning: ActiveLearningConfig = field(default_factory=ActiveLearningConfig)
    explainability: ExplainabilityConfig = field(default_factory=ExplainabilityConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    
    # Global settings
    device: str = "cuda"  # cuda, cpu, mps
    num_workers: int = 4
    random_seed: int = 42
    debug: bool = False
    
    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        return cls._from_dict(data)
    
    @classmethod
    def from_json(cls, path: str) -> "Config":
        """Load configuration from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        return cls._from_dict(data)
    
    @classmethod
    def _from_dict(cls, data: dict) -> "Config":
        """Build config from dictionary."""
        config = cls()
        for key, value in data.items():
            if hasattr(config, key):
                attr = getattr(config, key)
                if hasattr(attr, '__dataclass_fields__'):
                    for k, v in value.items():
                        if hasattr(attr, k):
                            setattr(attr, k, v)
                else:
                    setattr(config, key, value)
        return config
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        def _asdict(obj):
            if hasattr(obj, '__dataclass_fields__'):
                return {k: _asdict(v) for k, v in obj.__dict__.items()}
            elif isinstance(obj, Path):
                return str(obj)
            elif isinstance(obj, (list, tuple)):
                return [_asdict(i) for i in obj]
            elif isinstance(obj, dict):
                return {k: _asdict(v) for k, v in obj.items()}
            return obj
        return _asdict(self)
    
    def save_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
    
    def save_json(self, path: str) -> None:
        """Save configuration to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


# Global configuration instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get global configuration instance."""
    global _config
    if _config is None:
        _config = Config()
    return _config


def set_config(config: Config) -> None:
    """Set global configuration instance."""
    global _config
    _config = config


def load_config(path: str) -> Config:
    """Load and set global configuration from file."""
    if path.endswith('.yaml') or path.endswith('.yml'):
        config = Config.from_yaml(path)
    elif path.endswith('.json'):
        config = Config.from_json(path)
    else:
        raise ValueError(f"Unsupported config format: {path}")
    set_config(config)
    return config
