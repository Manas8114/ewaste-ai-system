"""IoT Simulation package for E-Waste AI System."""

from .smart_bin_simulator import (
    SmartBin, SmartBinSimulator, WasteCategory, 
    WasteDeposit, BinLocation
)
from .traffic_simulator import (
    TrafficSimulator, TrafficCondition, 
    RoadSegment, TrafficEvent
)

__all__ = [
    'SmartBin', 'SmartBinSimulator', 'WasteCategory',
    'WasteDeposit', 'BinLocation',
    'TrafficSimulator', 'TrafficCondition',
    'RoadSegment', 'TrafficEvent'
]
