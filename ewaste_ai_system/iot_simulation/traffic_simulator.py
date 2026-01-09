"""
Traffic Simulator for E-Waste AI System.
Simulates realistic traffic patterns affecting route optimization.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from enum import Enum

from utils.config import get_config, SimulationConfig
from utils.logger import get_logger


class TrafficCondition(Enum):
    """Traffic condition levels."""
    FREE_FLOW = (1.0, "free_flow")
    LIGHT = (1.3, "light")
    MODERATE = (1.6, "moderate")
    HEAVY = (2.0, "heavy")
    CONGESTED = (2.5, "congested")
    GRIDLOCK = (4.0, "gridlock")
    
    @property
    def speed_factor(self) -> float:
        """Multiplier for travel time."""
        return self.value[0]
    
    @property
    def name_str(self) -> str:
        return self.value[1]


@dataclass
class RoadSegment:
    """A segment of road between two points."""
    segment_id: str
    start_node: str
    end_node: str
    distance_km: float
    base_speed_kmh: float = 50.0
    road_type: str = "urban"  # highway, urban, residential
    
    # Current state
    current_traffic: TrafficCondition = TrafficCondition.FREE_FLOW
    incident_active: bool = False
    
    @property
    def current_travel_time(self) -> float:
        """Current travel time in hours."""
        effective_speed = self.base_speed_kmh / self.current_traffic.speed_factor
        if self.incident_active:
            effective_speed *= 0.5
        return self.distance_km / max(5.0, effective_speed)
    
    @property
    def fuel_consumption(self) -> float:
        """Estimated fuel consumption in liters."""
        # Higher consumption in congested traffic
        base_consumption = self.distance_km * 0.08  # L/km for truck
        traffic_factor = 1 + (self.current_traffic.speed_factor - 1) * 0.5
        return base_consumption * traffic_factor
    
    @property
    def emissions_kg(self) -> float:
        """CO2 emissions in kg."""
        return self.fuel_consumption * 2.31  # kg CO2 per liter diesel


@dataclass
class TrafficEvent:
    """A traffic event affecting road segments."""
    event_id: str
    event_type: str  # accident, construction, event, weather
    affected_segments: List[str]
    severity: float  # 0-1
    start_time: datetime
    expected_duration_hours: float
    
    def is_active(self, current_time: datetime) -> bool:
        end_time = self.start_time + timedelta(hours=self.expected_duration_hours)
        return self.start_time <= current_time <= end_time


class TrafficSimulator:
    """
    Simulates traffic patterns for route optimization.
    Models time-of-day patterns, random events, and spatial correlations.
    """
    
    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        random_seed: Optional[int] = None
    ):
        self.config = config or get_config().simulation
        self.logger = get_logger("TrafficSimulator")
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        self.segments: Dict[str, RoadSegment] = {}
        self.events: List[TrafficEvent] = []
        self.current_time: datetime = datetime.now()
        
        # Traffic pattern parameters
        self._initialize_patterns()
    
    def _initialize_patterns(self) -> None:
        """Initialize time-of-day traffic patterns."""
        hours = np.arange(24)
        
        # Morning rush (7-9 AM)
        morning_rush = np.exp(-((hours - 8)**2) / 2)
        
        # Evening rush (5-7 PM)
        evening_rush = np.exp(-((hours - 17.5)**2) / 2)
        
        # Combined pattern with baseline
        self.hourly_congestion = 0.3 + 0.7 * (morning_rush + evening_rush)
        self.hourly_congestion = self.hourly_congestion / self.hourly_congestion.max()
        
        # Day of week factors (Mon=0, Sun=6)
        self.daily_factors = np.array([1.0, 1.0, 1.0, 1.0, 1.1, 0.7, 0.5])
        
        # Road type base congestion
        self.road_type_factors = {
            "highway": 0.7,
            "urban": 1.0,
            "residential": 0.5
        }
    
    def initialize_network(
        self,
        node_positions: Dict[str, Tuple[float, float]],
        adjacency: Dict[str, List[str]]
    ) -> None:
        """
        Initialize road network from node positions and adjacency.
        
        Args:
            node_positions: Dict mapping node_id to (lat, lon)
            adjacency: Dict mapping node_id to list of connected node_ids
        """
        segment_id = 0
        
        for node_id, neighbors in adjacency.items():
            if node_id not in node_positions:
                continue
                
            pos1 = node_positions[node_id]
            
            for neighbor_id in neighbors:
                if neighbor_id not in node_positions:
                    continue
                
                pos2 = node_positions[neighbor_id]
                
                # Calculate distance
                distance = self._haversine(pos1, pos2)
                
                # Assign road type based on distance/location
                if distance > 5:
                    road_type = "highway"
                    base_speed = 80
                elif distance > 1:
                    road_type = "urban"
                    base_speed = 50
                else:
                    road_type = "residential"
                    base_speed = 30
                
                segment = RoadSegment(
                    segment_id=f"SEG_{segment_id:05d}",
                    start_node=node_id,
                    end_node=neighbor_id,
                    distance_km=distance,
                    base_speed_kmh=base_speed,
                    road_type=road_type
                )
                
                self.segments[segment.segment_id] = segment
                segment_id += 1
        
        self.logger.info(f"Initialized traffic network with {len(self.segments)} segments")
    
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
    
    def update_traffic(self, current_time: Optional[datetime] = None) -> None:
        """
        Update traffic conditions for all segments.
        """
        if current_time is not None:
            self.current_time = current_time
        
        hour = self.current_time.hour
        day_of_week = self.current_time.weekday()
        
        # Base congestion level
        base_congestion = (
            self.hourly_congestion[hour] * 
            self.daily_factors[day_of_week]
        )
        
        # Update each segment
        for segment in self.segments.values():
            # Road type factor
            road_factor = self.road_type_factors.get(segment.road_type, 1.0)
            
            # Add randomness
            noise = np.random.normal(0, 0.1)
            
            # Combined congestion score
            congestion_score = base_congestion * road_factor + noise
            congestion_score = np.clip(congestion_score, 0, 1)
            
            # Check for active events
            segment.incident_active = False
            for event in self.events:
                if event.is_active(self.current_time) and segment.segment_id in event.affected_segments:
                    congestion_score += event.severity * 0.5
                    segment.incident_active = True
            
            # Map to traffic condition
            segment.current_traffic = self._score_to_condition(congestion_score)
    
    def _score_to_condition(self, score: float) -> TrafficCondition:
        """Map congestion score to traffic condition."""
        if score < 0.2:
            return TrafficCondition.FREE_FLOW
        elif score < 0.4:
            return TrafficCondition.LIGHT
        elif score < 0.6:
            return TrafficCondition.MODERATE
        elif score < 0.75:
            return TrafficCondition.HEAVY
        elif score < 0.9:
            return TrafficCondition.CONGESTED
        else:
            return TrafficCondition.GRIDLOCK
    
    def generate_event(
        self,
        event_type: str = "accident",
        num_segments: int = 1,
        severity: Optional[float] = None,
        duration_hours: Optional[float] = None
    ) -> TrafficEvent:
        """Generate a random traffic event."""
        event_params = {
            "accident": (0.7, 1.5),    # (severity, duration)
            "construction": (0.4, 8.0),
            "event": (0.5, 4.0),
            "weather": (0.3, 2.0)
        }
        
        default_severity, default_duration = event_params.get(event_type, (0.5, 2.0))
        
        severity = severity if severity is not None else np.random.uniform(
            default_severity * 0.5, default_severity * 1.5
        )
        duration = duration_hours if duration_hours is not None else np.random.exponential(
            default_duration
        )
        
        # Select random segments
        segment_ids = list(self.segments.keys())
        if len(segment_ids) == 0:
            self.logger.debug("No segments in network, skipping event generation")
            return None
        
        num_affected = min(num_segments, len(segment_ids))
        affected = np.random.choice(segment_ids, size=num_affected, replace=False).tolist()
        
        event = TrafficEvent(
            event_id=f"EVT_{len(self.events):05d}",
            event_type=event_type,
            affected_segments=affected,
            severity=min(1.0, severity),
            start_time=self.current_time,
            expected_duration_hours=duration
        )
        
        self.events.append(event)
        self.logger.info(f"Generated traffic event: {event.event_id} ({event_type})")
        
        return event
    
    def get_segment_info(self, start_node: str, end_node: str) -> Optional[RoadSegment]:
        """Get segment between two nodes."""
        for segment in self.segments.values():
            if segment.start_node == start_node and segment.end_node == end_node:
                return segment
        return None
    
    def get_travel_time(self, start_node: str, end_node: str) -> float:
        """Get current travel time between nodes in hours."""
        segment = self.get_segment_info(start_node, end_node)
        if segment is None:
            return float('inf')
        return segment.current_travel_time
    
    def get_travel_cost(
        self,
        start_node: str,
        end_node: str,
        include_emissions: bool = True
    ) -> Dict[str, float]:
        """Get comprehensive travel cost between nodes."""
        segment = self.get_segment_info(start_node, end_node)
        if segment is None:
            return {
                "time_hours": float('inf'),
                "distance_km": float('inf'),
                "fuel_liters": float('inf'),
                "emissions_kg": float('inf')
            }
        
        return {
            "time_hours": segment.current_travel_time,
            "distance_km": segment.distance_km,
            "fuel_liters": segment.fuel_consumption,
            "emissions_kg": segment.emissions_kg if include_emissions else 0.0,
            "traffic_condition": segment.current_traffic.name_str
        }
    
    def get_network_state(self) -> Dict:
        """Get current state of entire network."""
        conditions_count = {}
        total_congestion = 0
        
        for segment in self.segments.values():
            cond = segment.current_traffic.name_str
            conditions_count[cond] = conditions_count.get(cond, 0) + 1
            total_congestion += segment.current_traffic.speed_factor
        
        avg_congestion = total_congestion / max(1, len(self.segments))
        
        return {
            "timestamp": self.current_time.isoformat(),
            "num_segments": len(self.segments),
            "condition_distribution": conditions_count,
            "average_congestion_factor": avg_congestion,
            "active_events": len([e for e in self.events if e.is_active(self.current_time)])
        }
    
    def step(self, hours: float = 1.0) -> None:
        """Advance simulation by specified hours."""
        self.current_time += timedelta(hours=hours)
        self.update_traffic()
        
        # Randomly generate events
        if np.random.random() < 0.05:  # 5% chance per step
            event_type = np.random.choice(["accident", "construction", "event", "weather"])
            self.generate_event(event_type)
    
    def reset(self, seed: Optional[int] = None) -> None:
        """Reset simulator state."""
        if seed is not None:
            np.random.seed(seed)
        
        self.current_time = datetime.now()
        self.events = []
        
        for segment in self.segments.values():
            segment.current_traffic = TrafficCondition.FREE_FLOW
            segment.incident_active = False
        
        self.update_traffic()
