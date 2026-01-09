"""
Smart Bin Simulator for E-Waste AI System.
Simulates IoT-enabled smart bins with fill levels, waste types, and sensor data.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import json
from enum import Enum

from utils.config import get_config, SimulationConfig
from utils.logger import get_logger


class WasteCategory(Enum):
    """E-waste categories with material properties."""
    SMARTPHONE = ("smartphone", 0.15, 35.0, 0.3)      # name, avg_weight_kg, value_usd_kg, hazard
    LAPTOP = ("laptop", 2.5, 25.0, 0.4)
    TABLET = ("tablet", 0.5, 28.0, 0.3)
    MONITOR = ("monitor", 5.0, 8.0, 0.5)
    KEYBOARD = ("keyboard", 0.8, 1.5, 0.1)
    MOUSE = ("mouse", 0.1, 1.2, 0.1)
    PRINTER = ("printer", 8.0, 5.0, 0.4)
    CABLE = ("cable", 0.3, 4.0, 0.2)
    BATTERY = ("battery", 0.2, 12.0, 0.9)
    CHARGER = ("charger", 0.15, 2.5, 0.2)
    PCB = ("pcb", 0.1, 55.0, 0.6)
    HARD_DRIVE = ("hard_drive", 0.4, 18.0, 0.3)
    RAM = ("ram", 0.05, 40.0, 0.2)
    SPEAKER = ("speaker", 1.0, 4.0, 0.2)
    OTHER = ("other", 0.5, 2.0, 0.3)
    
    @property
    def avg_weight(self) -> float:
        return self.value[1]
    
    @property
    def value_per_kg(self) -> float:
        return self.value[2]
    
    @property
    def hazard_level(self) -> float:
        return self.value[3]


@dataclass
class BinLocation:
    """Geographic location with optional metadata."""
    latitude: float
    longitude: float
    zone_id: str = "default"
    location_type: str = "residential"  # residential, commercial, industrial
    
    def to_coords(self) -> Tuple[float, float]:
        return (self.latitude, self.longitude)
    
    def distance_to(self, other: "BinLocation") -> float:
        """Haversine distance in kilometers."""
        R = 6371  # Earth radius in km
        lat1, lon1 = np.radians(self.latitude), np.radians(self.longitude)
        lat2, lon2 = np.radians(other.latitude), np.radians(other.longitude)
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        
        return R * c


@dataclass
class WasteDeposit:
    """Single waste deposit event."""
    timestamp: datetime
    category: WasteCategory
    weight: float  # kg
    estimated_value: float  # USD
    hazard_score: float
    
    @classmethod
    def generate_random(
        cls,
        timestamp: datetime,
        category_weights: Optional[Dict[WasteCategory, float]] = None
    ) -> "WasteDeposit":
        """Generate a random waste deposit."""
        if category_weights is None:
            category_weights = {cat: 1.0 for cat in WasteCategory}
        
        # Normalize weights
        total = sum(category_weights.values())
        probs = [w/total for w in category_weights.values()]
        categories = list(category_weights.keys())
        
        category = np.random.choice(categories, p=probs)
        
        # Randomize weight around average
        weight = max(0.01, np.random.normal(category.avg_weight, category.avg_weight * 0.3))
        
        # Calculate value with some randomness
        value_per_kg = category.value_per_kg * np.random.uniform(0.8, 1.2)
        estimated_value = weight * value_per_kg
        
        # Hazard score with slight variation
        hazard_score = min(1.0, max(0.0, 
            category.hazard_level + np.random.normal(0, 0.1)))
        
        return cls(
            timestamp=timestamp,
            category=category,
            weight=weight,
            estimated_value=estimated_value,
            hazard_score=hazard_score
        )


@dataclass
class SmartBin:
    """
    Smart bin with IoT sensors.
    Tracks fill level, waste composition, and generates sensor readings.
    """
    bin_id: str
    location: BinLocation
    capacity: float = 100.0  # kg
    
    # State
    current_fill: float = 0.0
    waste_inventory: Dict[WasteCategory, float] = field(default_factory=dict)
    deposit_history: List[WasteDeposit] = field(default_factory=list)
    last_emptied: Optional[datetime] = None
    
    # Sensor noise parameters
    fill_sensor_noise: float = 0.02
    gps_noise: float = 0.0001
    
    def __post_init__(self):
        self.waste_inventory = {cat: 0.0 for cat in WasteCategory}
    
    @property
    def fill_level(self) -> float:
        """Current fill level as percentage (0-1)."""
        return min(1.0, self.current_fill / self.capacity)
    
    @property
    def is_overflowing(self) -> bool:
        """Check if bin is at or above overflow threshold."""
        config = get_config()
        return self.fill_level >= config.simulation.overflow_threshold
    
    @property
    def total_value(self) -> float:
        """Total economic value of contents."""
        return sum(
            weight * cat.value_per_kg 
            for cat, weight in self.waste_inventory.items()
        )
    
    @property
    def average_hazard(self) -> float:
        """Weighted average hazard score."""
        if self.current_fill == 0:
            return 0.0
        
        total_hazard = sum(
            weight * cat.hazard_level 
            for cat, weight in self.waste_inventory.items()
        )
        return total_hazard / self.current_fill
    
    @property
    def waste_distribution(self) -> Dict[str, float]:
        """Normalized distribution of waste types."""
        if self.current_fill == 0:
            return {cat.value[0]: 0.0 for cat in WasteCategory}
        
        return {
            cat.value[0]: weight / self.current_fill 
            for cat, weight in self.waste_inventory.items()
        }
    
    def deposit(self, waste: WasteDeposit) -> bool:
        """
        Add waste to bin.
        Returns True if deposit successful, False if bin full.
        """
        if self.current_fill + waste.weight > self.capacity * 1.1:  # Allow 10% overflow
            return False
        
        self.current_fill += waste.weight
        self.waste_inventory[waste.category] += waste.weight
        self.deposit_history.append(waste)
        
        return True
    
    def empty(self, timestamp: datetime) -> Dict[str, float]:
        """Empty the bin and return collected materials."""
        collected = {
            cat.value[0]: weight 
            for cat, weight in self.waste_inventory.items()
            if weight > 0
        }
        
        # Reset state
        self.current_fill = 0.0
        self.waste_inventory = {cat: 0.0 for cat in WasteCategory}
        self.last_emptied = timestamp
        
        return collected
    
    def get_sensor_reading(self, timestamp: datetime) -> Dict:
        """
        Generate IoT sensor reading with realistic noise.
        """
        # Add sensor noise
        noisy_fill = self.fill_level + np.random.normal(0, self.fill_sensor_noise)
        noisy_fill = np.clip(noisy_fill, 0, 1)
        
        noisy_lat = self.location.latitude + np.random.normal(0, self.gps_noise)
        noisy_lon = self.location.longitude + np.random.normal(0, self.gps_noise)
        
        return {
            "bin_id": self.bin_id,
            "timestamp": timestamp.isoformat(),
            "location": {
                "latitude": noisy_lat,
                "longitude": noisy_lon,
                "zone_id": self.location.zone_id,
                "location_type": self.location.location_type
            },
            "fill_level": float(noisy_fill),
            "current_weight_kg": float(self.current_fill),
            "waste_type_distribution": self.waste_distribution,
            "estimated_value_usd": float(self.total_value),
            "hazard_score": float(self.average_hazard),
            "is_overflow_risk": self.is_overflowing,
            "hours_since_emptied": self._hours_since_emptied(timestamp)
        }
    
    def _hours_since_emptied(self, current_time: datetime) -> float:
        if self.last_emptied is None:
            return 168.0  # Default to 1 week
        delta = current_time - self.last_emptied
        return delta.total_seconds() / 3600


class SmartBinSimulator:
    """
    Simulator for a network of smart bins.
    Generates realistic e-waste deposit patterns.
    """
    
    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        random_seed: Optional[int] = None
    ):
        self.config = config or get_config().simulation
        self.logger = get_logger("SmartBinSimulator")
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        self.bins: Dict[str, SmartBin] = {}
        self.current_time: datetime = datetime.now()
        
        # Location-based deposit patterns
        self.location_patterns = {
            "residential": {
                WasteCategory.SMARTPHONE: 2.0,
                WasteCategory.CHARGER: 1.5,
                WasteCategory.CABLE: 1.5,
                WasteCategory.KEYBOARD: 0.8,
                WasteCategory.MOUSE: 0.8,
                WasteCategory.OTHER: 1.0
            },
            "commercial": {
                WasteCategory.LAPTOP: 2.0,
                WasteCategory.MONITOR: 1.5,
                WasteCategory.PRINTER: 1.5,
                WasteCategory.KEYBOARD: 1.2,
                WasteCategory.PCB: 0.5,
                WasteCategory.OTHER: 1.0
            },
            "industrial": {
                WasteCategory.PCB: 3.0,
                WasteCategory.HARD_DRIVE: 2.0,
                WasteCategory.RAM: 2.0,
                WasteCategory.BATTERY: 1.5,
                WasteCategory.CABLE: 1.5,
                WasteCategory.OTHER: 1.0
            }
        }
        
        # Time-of-day deposit rate multipliers
        self.hourly_patterns = self._generate_hourly_patterns()
    
    def _generate_hourly_patterns(self) -> Dict[str, np.ndarray]:
        """Generate realistic hourly deposit patterns by location type."""
        hours = np.arange(24)
        
        # Residential: peaks in evening
        residential = 0.3 + 0.7 * np.exp(-((hours - 19)**2) / 20)
        residential += 0.3 * np.exp(-((hours - 10)**2) / 30)  # Weekend morning peak
        
        # Commercial: business hours
        commercial = np.where(
            (hours >= 9) & (hours <= 17),
            1.0,
            0.2
        ).astype(float)
        commercial = np.convolve(commercial, np.ones(3)/3, mode='same')  # Smooth
        
        # Industrial: shift-based
        industrial = 0.5 + 0.5 * (np.sin(hours * np.pi / 8) + 1) / 2
        
        return {
            "residential": residential / residential.max(),
            "commercial": commercial / commercial.max(),
            "industrial": industrial / industrial.max()
        }
    
    def initialize_bins(
        self,
        num_bins: Optional[int] = None,
        center_lat: float = 40.7128,
        center_lon: float = -74.0060,
        spread: float = 0.1
    ) -> None:
        """
        Initialize a network of smart bins in a geographic area.
        """
        num_bins = num_bins or self.config.num_bins
        
        # Distribute location types
        location_types = np.random.choice(
            ["residential", "commercial", "industrial"],
            size=num_bins,
            p=[0.6, 0.3, 0.1]
        )
        
        for i in range(num_bins):
            bin_id = f"BIN_{i:04d}"
            
            # Generate location with clustering
            lat = center_lat + np.random.normal(0, spread)
            lon = center_lon + np.random.normal(0, spread)
            zone_id = f"zone_{int((lat - center_lat + spread) / (spread/3))}_{int((lon - center_lon + spread) / (spread/3))}"
            
            location = BinLocation(
                latitude=lat,
                longitude=lon,
                zone_id=zone_id,
                location_type=location_types[i]
            )
            
            # Vary bin capacities
            capacity = self.config.bin_capacity * np.random.uniform(0.8, 1.2)
            
            self.bins[bin_id] = SmartBin(
                bin_id=bin_id,
                location=location,
                capacity=capacity
            )
        
        self.logger.info(f"Initialized {num_bins} smart bins")
    
    def simulate_deposits(
        self,
        duration_hours: float = 1.0,
        time_step_minutes: float = 15.0
    ) -> List[Dict]:
        """
        Simulate waste deposits over a time period.
        Returns list of sensor readings.
        """
        readings = []
        steps = int(duration_hours * 60 / time_step_minutes)
        
        for _ in range(steps):
            hour = self.current_time.hour
            
            for bin_id, smart_bin in self.bins.items():
                # Get location-specific pattern
                loc_type = smart_bin.location.location_type
                category_weights = self.location_patterns.get(
                    loc_type, 
                    {cat: 1.0 for cat in WasteCategory}
                )
                
                # Time-based rate adjustment
                time_factor = self.hourly_patterns[loc_type][hour]
                
                # Poisson process for number of deposits
                base_rate = self.config.fill_rate_mean * (time_step_minutes / 60)
                adjusted_rate = base_rate * time_factor
                num_deposits = np.random.poisson(adjusted_rate / 10)  # Scale down
                
                for _ in range(num_deposits):
                    deposit = WasteDeposit.generate_random(
                        self.current_time,
                        category_weights
                    )
                    smart_bin.deposit(deposit)
                
                # Generate sensor reading
                readings.append(smart_bin.get_sensor_reading(self.current_time))
            
            # Advance time
            self.current_time += timedelta(minutes=time_step_minutes)
        
        return readings
    
    def get_all_readings(self) -> List[Dict]:
        """Get current sensor readings from all bins."""
        return [
            smart_bin.get_sensor_reading(self.current_time)
            for smart_bin in self.bins.values()
        ]
    
    def empty_bin(self, bin_id: str) -> Optional[Dict[str, float]]:
        """Empty a specific bin and return collected materials."""
        if bin_id not in self.bins:
            self.logger.warning(f"Bin {bin_id} not found")
            return None
        
        return self.bins[bin_id].empty(self.current_time)
    
    def get_priority_bins(
        self,
        threshold: float = 0.7,
        max_bins: int = 10
    ) -> List[str]:
        """Get bins above fill threshold, sorted by priority."""
        priority_bins = []
        
        for bin_id, smart_bin in self.bins.items():
            if smart_bin.fill_level >= threshold:
                # Priority score: fill level + hazard + value
                priority = (
                    smart_bin.fill_level * 0.4 +
                    smart_bin.average_hazard * 0.3 +
                    min(1.0, smart_bin.total_value / 100) * 0.3
                )
                priority_bins.append((bin_id, priority))
        
        priority_bins.sort(key=lambda x: x[1], reverse=True)
        return [bin_id for bin_id, _ in priority_bins[:max_bins]]
    
    def reset(self, seed: Optional[int] = None) -> None:
        """Reset simulator state."""
        if seed is not None:
            np.random.seed(seed)
        
        self.current_time = datetime.now()
        for smart_bin in self.bins.values():
            smart_bin.current_fill = 0.0
            smart_bin.waste_inventory = {cat: 0.0 for cat in WasteCategory}
            smart_bin.deposit_history = []
            smart_bin.last_emptied = None
    
    def to_json(self) -> str:
        """Export current state to JSON."""
        return json.dumps({
            "timestamp": self.current_time.isoformat(),
            "num_bins": len(self.bins),
            "readings": self.get_all_readings()
        }, indent=2)
