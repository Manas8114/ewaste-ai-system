# AI-Driven E-Waste Collection Optimization and Intelligent Sorting System

## Overview

A research-grade AI system for optimizing e-waste collection routes using Graph Neural Networks and Multi-Objective Reinforcement Learning, combined with intelligent sorting using multi-task YOLOv8.

## Features

- **Graph-based Multi-Objective Route Optimization**: GNN encoder with MORL for Pareto-optimal routing
- **Value-Aware Intelligent Sorting**: YOLOv8 with economic value and hazard estimation heads
- **Digital Twin Simulation**: City-scale simulation for training and evaluation
- **Active Learning**: Uncertainty sampling for data-efficient labeling
- **Explainable AI**: SHAP for routing decisions, Grad-CAM for sorting

## Project Structure

```
ewaste_ai_system/
├── data/                    # Raw, processed, and synthetic datasets
├── iot_simulation/          # Smart bin and traffic simulators
├── digital_twin/            # City graph and RL environment
├── routing/                 # GNN encoder, MORL agent, rewards
├── sorting/                 # Multi-task YOLOv8 model
├── active_learning/         # Uncertainty sampling and retraining
├── explainability/          # SHAP and Grad-CAM modules
├── evaluation/              # Metrics and ablation studies
├── experiments/             # Training and simulation scripts
└── utils/                   # Configuration and logging
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
# Train routing agent
python experiments/train_routing.py

# Train sorting model
python experiments/train_sorting.py

# Run city simulation
python experiments/simulate_city.py
```

## Tech Stack

- PyTorch, PyTorch Geometric
- Stable-Baselines3
- Ultralytics YOLOv8
- SHAP, Grad-CAM
- MLflow, NetworkX

## License

MIT License
