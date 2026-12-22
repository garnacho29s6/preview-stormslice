"""Backward-compatible re-export shim pointing to core.nr_phy_mac & core.camara_gateway."""
from core.camara_gateway import CamaraGateway as CamaraQoDRegistry
from core.nr_phy_mac import (
    PRESET_SCENARIOS,
    SimulationInput,
    SimulationMetrics,
    run_monte_carlo_benchmark as run_comparison_benchmark,
    simulate_step,
)

__all__ = [
    "CamaraQoDRegistry",
    "PRESET_SCENARIOS",
    "SimulationInput",
    "SimulationMetrics",
    "run_comparison_benchmark",
    "simulate_step",
]
