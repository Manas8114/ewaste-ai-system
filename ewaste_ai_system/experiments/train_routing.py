"""
Training script for routing agent.
Trains GNN-MORL agent on digital twin environment.
"""

import sys
import argparse
from pathlib import Path
import json
from datetime import datetime

import numpy as np
import torch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from digital_twin import TwinEnvironment, GymTwinEnvironment
from routing import create_morl_agent, create_gnn_encoder
from evaluation import create_metrics_calculator
from utils import get_config, set_config, Config, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Train routing agent")
    parser.add_argument("--episodes", type=int, default=1000, help="Training episodes")
    parser.add_argument("--max-steps", type=int, default=200, help="Max steps per episode")
    parser.add_argument("--num-bins", type=int, default=50, help="Number of bins")
    parser.add_argument("--num-vehicles", type=int, default=3, help="Number of vehicles")
    parser.add_argument("--gnn-type", type=str, default="graphsage", choices=["graphsage", "gat", "gcn"])
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="Device (cuda/cpu/auto)")
    parser.add_argument("--save-dir", type=str, default="models/routing", help="Model save directory")
    parser.add_argument("--log-interval", type=int, default=10, help="Logging interval")
    parser.add_argument("--eval-interval", type=int, default=50, help="Evaluation interval")
    return parser.parse_args()


def setup_experiment(args):
    """Setup experiment configuration."""
    config = get_config()
    
    # Update config from args
    config.simulation.num_bins = args.num_bins
    config.simulation.num_vehicles = args.num_vehicles
    config.simulation.random_seed = args.seed
    config.routing.gnn_type = args.gnn_type
    config.routing.learning_rate = args.lr
    config.routing.train_episodes = args.episodes
    
    if args.device == "auto":
        config.device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        config.device = args.device
    
    set_config(config)
    
    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # Create save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    return config, save_dir


def train(args):
    """Main training loop."""
    logger = get_logger("TrainRouting")
    config, save_dir = setup_experiment(args)
    
    logger.info(f"Training routing agent with config: {config.routing}")
    logger.info(f"Device: {config.device}")
    
    # Create environment
    logger.info("Initializing environment...")
    env = TwinEnvironment(
        sim_config=config.simulation,
        routing_config=config.routing,
        random_seed=args.seed
    )
    env.initialize(
        num_bins=args.num_bins,
        num_vehicles=args.num_vehicles
    )
    
    # Create agent
    num_actions = len(env.city_graph.node_ids)
    agent = create_morl_agent(
        num_actions=num_actions,
        config=config.routing,
        device=config.device
    )
    
    logger.info(f"Agent created with {num_actions} possible actions")
    
    # Metrics
    metrics_calc = create_metrics_calculator()
    
    # Training history
    history = {
        "episode": [],
        "reward": [],
        "distance": [],
        "emissions": [],
        "value_recovered": [],
        "bins_collected": [],
        "epsilon": [],
        "loss": []
    }
    
    best_reward = float('-inf')
    
    # Training loop
    for episode in range(1, args.episodes + 1):
        episode_stats = agent.train_episode(env, max_steps=args.max_steps)
        
        # Get Pareto metrics
        pareto_metrics = env.get_pareto_metrics()
        
        # Record history
        history["episode"].append(episode)
        history["reward"].append(episode_stats["scalar_reward"])
        history["distance"].append(pareto_metrics.get("total_distance_km", 0))
        history["emissions"].append(pareto_metrics.get("total_emissions_kg", 0))
        history["value_recovered"].append(pareto_metrics.get("value_recovered_usd", 0))
        history["bins_collected"].append(pareto_metrics.get("bins_collected", 0))
        history["epsilon"].append(episode_stats["epsilon"])
        history["loss"].append(episode_stats["avg_loss"])
        
        # Logging
        if episode % args.log_interval == 0:
            avg_reward = np.mean(history["reward"][-args.log_interval:])
            avg_loss = np.mean([l for l in history["loss"][-args.log_interval:] if l > 0])
            
            logger.info(
                f"Episode {episode}/{args.episodes} | "
                f"Reward: {avg_reward:.2f} | "
                f"Distance: {pareto_metrics.get('total_distance_km', 0):.1f} km | "
                f"Bins: {pareto_metrics.get('bins_collected', 0)} | "
                f"Epsilon: {episode_stats['epsilon']:.3f} | "
                f"Loss: {avg_loss:.4f}"
            )
        
        # Save best model
        if episode_stats["scalar_reward"] > best_reward:
            best_reward = episode_stats["scalar_reward"]
            agent.save(str(save_dir / "best_model.pt"))
        
        # Periodic evaluation
        if episode % args.eval_interval == 0:
            eval_metrics = evaluate(agent, env, num_episodes=5)
            logger.info(f"Evaluation: {eval_metrics}")
    
    # Save final model and history
    agent.save(str(save_dir / "final_model.pt"))
    
    with open(save_dir / "training_history.json", 'w') as f:
        json.dump(history, f, indent=2)
    
    # Get Pareto front
    pareto_front = agent.get_pareto_front()
    with open(save_dir / "pareto_front.json", 'w') as f:
        json.dump(pareto_front, f, indent=2)
    
    logger.info(f"Training complete. Best reward: {best_reward:.2f}")
    logger.info(f"Models saved to {save_dir}")
    
    return agent, history


def evaluate(agent, env, num_episodes: int = 10):
    """Evaluate trained agent."""
    total_reward = 0
    total_distance = 0
    total_bins = 0
    
    original_epsilon = agent.epsilon
    agent.epsilon = 0  # Greedy evaluation
    
    for _ in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        
        for _ in range(200):
            action_space = env.get_action_space()
            if not action_space:
                break
            
            vehicle_id = list(action_space.keys())[0]
            valid_actions = [env.city_graph.node_ids.index(a) 
                           for a in action_space[vehicle_id] 
                           if a in env.city_graph.node_ids]
            
            if not valid_actions:
                break
            
            action = agent.select_action(state, valid_actions, training=False)
            action_str = env.city_graph.node_ids[action]
            
            next_state, rewards, done, truncated, _ = env.step({vehicle_id: action_str})
            
            episode_reward += sum(rewards.values())
            state = next_state
            
            if done or truncated:
                break
        
        pareto = env.get_pareto_metrics()
        total_reward += episode_reward
        total_distance += pareto.get("total_distance_km", 0)
        total_bins += pareto.get("bins_collected", 0)
    
    agent.epsilon = original_epsilon
    
    return {
        "avg_reward": total_reward / num_episodes,
        "avg_distance": total_distance / num_episodes,
        "avg_bins": total_bins / num_episodes
    }


if __name__ == "__main__":
    args = parse_args()
    train(args)
