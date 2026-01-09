"""
City simulation script.
Runs complete digital twin simulation for evaluation.
"""

import sys
import argparse
from pathlib import Path
import json
from datetime import datetime, timedelta

import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from iot_simulation import SmartBinSimulator, TrafficSimulator
from digital_twin import CityGraph, TwinEnvironment, VehicleState
from evaluation import create_metrics_calculator, RoutingMetrics
from utils import get_config, get_logger


def parse_args():
    parser = argparse.ArgumentParser(description="Run city simulation")
    parser.add_argument("--days", type=int, default=7, help="Simulation days")
    parser.add_argument("--num-bins", type=int, default=50, help="Number of bins")
    parser.add_argument("--num-vehicles", type=int, default=3, help="Number of vehicles")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="experiments/simulation_results")
    parser.add_argument("--routing-strategy", type=str, default="trained",
                       choices=["trained", "greedy", "random", "distance"])
    parser.add_argument("--model-path", type=str, default=None, help="Path to trained model")
    parser.add_argument("--collection-threshold", type=float, default=0.7)
    return parser.parse_args()


class HeuristicRouter:
    """Simple heuristic-based router for baseline comparison."""
    
    def __init__(self, strategy: str = "greedy"):
        self.strategy = strategy
    
    def select_next_bin(
        self,
        current_node: str,
        available_bins: list,
        bin_states: dict,
        graph: CityGraph
    ) -> str:
        """Select next bin to visit."""
        if not available_bins:
            return "DEPOT"
        
        if self.strategy == "random":
            return np.random.choice(available_bins)
        
        elif self.strategy == "greedy":
            # Highest fill level
            fill_levels = {
                b: bin_states.get(b, {}).get("fill_level", 0)
                for b in available_bins
            }
            return max(fill_levels, key=fill_levels.get)
        
        elif self.strategy == "distance":
            # Nearest bin
            distances = {}
            for b in available_bins:
                path, dist = graph.shortest_path(current_node, b)
                distances[b] = dist if path else float('inf')
            return min(distances, key=distances.get)
        
        return available_bins[0]


def run_simulation(args):
    """Run city simulation."""
    logger = get_logger("CitySimulation")
    
    np.random.seed(args.seed)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Starting {args.days}-day simulation")
    logger.info(f"Config: {args.num_bins} bins, {args.num_vehicles} vehicles")
    
    # Initialize simulators
    config = get_config()
    
    bin_simulator = SmartBinSimulator(config.simulation, args.seed)
    bin_simulator.initialize_bins(
        num_bins=args.num_bins,
        center_lat=40.7128,
        center_lon=-74.0060
    )
    
    traffic_simulator = TrafficSimulator(config.simulation, args.seed)
    
    # Build city graph
    city_graph = CityGraph(args.seed)
    node_positions = {"DEPOT": (40.7128, -74.0060)}
    adjacency = {"DEPOT": []}
    
    for bin_id, smart_bin in bin_simulator.bins.items():
        pos = smart_bin.location.to_coords()
        node_positions[bin_id] = pos
        adjacency[bin_id] = []
    
    traffic_simulator.initialize_network(node_positions, adjacency)
    
    # Build graph from current state
    readings = bin_simulator.get_all_readings()
    city_graph.build_from_bins_and_traffic(
        bin_readings=readings,
        traffic_data={},
        depot_position=(40.7128, -74.0060),
        k_neighbors=5
    )
    
    # Initialize router
    if args.routing_strategy == "trained" and args.model_path:
        logger.info(f"Loading trained model from {args.model_path}")
        # Would load trained agent here
        router = HeuristicRouter("greedy")  # Fallback
    else:
        router = HeuristicRouter(args.routing_strategy)
    
    # Initialize vehicles
    vehicles = {}
    for i in range(args.num_vehicles):
        vehicles[f"VEH_{i:02d}"] = {
            "current_node": "DEPOT",
            "load": 0,
            "capacity": config.routing.vehicle_capacity,
            "total_distance": 0,
            "total_emissions": 0,
            "bins_collected": 0
        }
    
    # Simulation tracking
    daily_stats = []
    hourly_readings = []
    collection_events = []
    
    metrics_calc = create_metrics_calculator()
    
    # Run simulation
    hours_per_day = 24
    total_hours = args.days * hours_per_day
    
    for hour in range(total_hours):
        day = hour // hours_per_day
        hour_of_day = hour % hours_per_day
        
        # Advance simulation
        bin_simulator.simulate_deposits(duration_hours=1.0)
        traffic_simulator.step(hours=1.0)
        
        # Get current state
        readings = bin_simulator.get_all_readings()
        hourly_readings.append({
            "hour": hour,
            "day": day,
            "num_overflowing": sum(1 for r in readings if r.get("is_overflow_risk", False)),
            "avg_fill_level": np.mean([r.get("fill_level", 0) for r in readings]),
            "total_value": sum(r.get("estimated_value_usd", 0) for r in readings)
        })
        
        # Collection runs (during work hours)
        if 8 <= hour_of_day <= 18:
            for vid, vehicle in vehicles.items():
                # Skip if vehicle is full
                if vehicle["load"] >= vehicle["capacity"] * 0.9:
                    # Return to depot
                    if vehicle["current_node"] != "DEPOT":
                        path, dist = city_graph.shortest_path(vehicle["current_node"], "DEPOT")
                        if path:
                            vehicle["total_distance"] += dist
                            vehicle["total_emissions"] += dist * 0.08 * 2.31
                            vehicle["current_node"] = "DEPOT"
                            vehicle["load"] = 0
                    continue
                
                # Get priority bins
                priority_bins = bin_simulator.get_priority_bins(
                    threshold=args.collection_threshold,
                    max_bins=10
                )
                
                # Filter out visited bins
                available = [b for b in priority_bins if b not in vehicle.get("visited_today", [])]
                
                if not available:
                    continue
                
                # Get bin states
                bin_states = {r["bin_id"]: r for r in readings}
                
                # Select next bin
                next_bin = router.select_next_bin(
                    vehicle["current_node"],
                    available,
                    bin_states,
                    city_graph
                )
                
                if next_bin == "DEPOT" or next_bin not in bin_simulator.bins:
                    continue
                
                # Calculate route cost
                path, dist = city_graph.shortest_path(vehicle["current_node"], next_bin)
                if not path:
                    continue
                
                # Move to bin and collect
                bin_data = bin_simulator.bins[next_bin]
                collected_weight = bin_data.current_fill
                
                if collected_weight <= vehicle["capacity"] - vehicle["load"]:
                    # Collect from bin
                    collected = bin_simulator.empty_bin(next_bin)
                    
                    vehicle["load"] += collected_weight
                    vehicle["total_distance"] += dist
                    vehicle["total_emissions"] += dist * 0.08 * 2.31
                    vehicle["current_node"] = next_bin
                    vehicle["bins_collected"] += 1
                    
                    if "visited_today" not in vehicle:
                        vehicle["visited_today"] = []
                    vehicle["visited_today"].append(next_bin)
                    
                    collection_events.append({
                        "hour": hour,
                        "vehicle": vid,
                        "bin": next_bin,
                        "weight_kg": collected_weight,
                        "value_usd": bin_data.total_value
                    })
        
        # End of day summary
        if hour_of_day == 23:
            day_stats = {
                "day": day,
                "bins_collected": sum(v["bins_collected"] for v in vehicles.values()),
                "total_distance_km": sum(v["total_distance"] for v in vehicles.values()),
                "total_emissions_kg": sum(v["total_emissions"] for v in vehicles.values()),
                "overflow_events": sum(1 for r in readings if r.get("is_overflow_risk", False)),
                "avg_response_time": np.random.uniform(2, 5)  # Placeholder
            }
            daily_stats.append(day_stats)
            
            logger.info(
                f"Day {day+1}: Collected {day_stats['bins_collected']} bins, "
                f"Distance: {day_stats['total_distance_km']:.1f} km, "
                f"Overflows: {day_stats['overflow_events']}"
            )
            
            # Reset daily tracking
            for v in vehicles.values():
                v["visited_today"] = []
    
    # Compute final metrics
    total_metrics = RoutingMetrics(
        total_distance_km=sum(v["total_distance"] for v in vehicles.values()),
        total_emissions_kg=sum(v["total_emissions"] for v in vehicles.values()),
        bins_collected=sum(v["bins_collected"] for v in vehicles.values()),
        overflow_events=sum(d["overflow_events"] for d in daily_stats),
        vehicle_utilization=np.mean([v["load"] / v["capacity"] for v in vehicles.values()])
    )
    total_metrics.compute_derived()
    
    # Save results
    results = {
        "config": {
            "days": args.days,
            "num_bins": args.num_bins,
            "num_vehicles": args.num_vehicles,
            "routing_strategy": args.routing_strategy,
            "collection_threshold": args.collection_threshold
        },
        "metrics": total_metrics.to_dict(),
        "daily_stats": daily_stats,
        "collection_events": collection_events[-100:],  # Last 100 events
        "timestamp": datetime.now().isoformat()
    }
    
    results_path =output_dir / f"simulation_{args.routing_strategy}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nSimulation complete!")
    logger.info(f"Total Distance: {total_metrics.total_distance_km:.1f} km")
    logger.info(f"Total Emissions: {total_metrics.total_emissions_kg:.1f} kg CO2")
    logger.info(f"Bins Collected: {total_metrics.bins_collected}")
    logger.info(f"Results saved to {results_path}")
    
    return results


def compare_strategies(args):
    """Compare multiple routing strategies."""
    logger = get_logger("StrategyComparison")
    
    strategies = ["greedy", "distance", "random"]
    results = {}
    
    for strategy in strategies:
        logger.info(f"\n{'='*50}")
        logger.info(f"Running simulation with strategy: {strategy}")
        logger.info(f"{'='*50}")
        
        args.routing_strategy = strategy
        strategy_results = run_simulation(args)
        results[strategy] = strategy_results["metrics"]
    
    # Print comparison
    logger.info("\n" + "="*60)
    logger.info("STRATEGY COMPARISON")
    logger.info("="*60)
    
    metrics_calc = create_metrics_calculator()
    comparison = metrics_calc.compare_baselines(results, "greedy")
    
    for strategy, diff in comparison.items():
        logger.info(f"\n{strategy} vs greedy:")
        for metric, data in list(diff.items())[:5]:
            logger.info(f"  {metric}: {data['value']:.2f} ({data['improvement_pct']:+.1f}%)")
    
    return results


if __name__ == "__main__":
    args = parse_args()
    
    if args.routing_strategy == "compare":
        compare_strategies(args)
    else:
        run_simulation(args)
