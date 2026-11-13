"""
thermal_hbm34.py — Thermal-Aware HBM3/4 Refresh and Power-Gating Controller
===========================================================================
Implements Pillar 3 of the HBM Thermal Scheduler architecture:
1. Dynamic Per-Layer Refresh Rate Scaling (tREFI scaling):
   - T < 70.0 °C:        1x Refresh (nominal tREFI = 3.900 µs, 6,240 cycles)
   - 70.0 <= T < 80.0 °C: 2x Refresh (doubled rate, tREFI = 1.950 µs, 3,120 cycles)
   - T >= 80.0 °C:        4x Refresh (quadrupled rate, tREFI = 0.975 µs, 1,560 cycles)

2. Aggressive CKE Power-Down Gating:
   - When a layer exceeds thermal threshold (70 °C / 80 °C), idle banks on that
     layer are transitioned into CKE power-down state (suppressing IDD3N active
     standby current to IDD2N precharge standby).

EEL 6938 — HBM Thermal Scheduler
Michael Castiglia & Gabriel Martin | Fall 2026 | UCF
"""

from typing import List, Dict, Any, Tuple


class ThermalRefreshPolicy:
    """Calculates refresh rate multiplier and effective tREFI interval from temperature."""

    NOMINAL_TREFI_CYCLES: int = 7800  # 3.9 µs @ 2.0 GHz clock (HBM4 default; 6240 @ 1.6 GHz for HBM3)
    THRESHOLD_WARM_C: float = 70.0    # 2x refresh threshold
    THRESHOLD_HOT_C: float = 80.0     # 4x refresh threshold

    @classmethod
    def get_multiplier(cls, temp_C: float) -> int:
        """Return refresh frequency multiplier (1x, 2x, or 4x)."""
        if temp_C >= cls.THRESHOLD_HOT_C:
            return 4
        elif temp_C >= cls.THRESHOLD_WARM_C:
            return 2
        return 1

    @classmethod
    def get_effective_trefi(cls, temp_C: float) -> int:
        """Return effective tREFI interval in controller clock cycles."""
        multiplier = cls.get_multiplier(temp_C)
        return cls.NOMINAL_TREFI_CYCLES // multiplier


class ThermalCKEGating:
    """Manages clock-enable (CKE) power-down gating based on thermal conditions."""

    @classmethod
    def get_idle_threshold(cls, temp_C: float) -> int:
        """
        Return the number of idle cycles before asserting CKE power-down:
        - Normal (<70 °C): 32 cycles
        - Warm (70–80 °C): 8 cycles
        - Hot (>=80 °C):   2 cycles (aggressive power-down)
        """
        if temp_C >= ThermalRefreshPolicy.THRESHOLD_HOT_C:
            return 2
        elif temp_C >= ThermalRefreshPolicy.THRESHOLD_WARM_C:
            return 8
        return 32


class ThermalAwareController:
    """
    Thermal-Aware Controller extension that tracks per-layer temperatures,
    schedules per-layer refresh intervals, and manages CKE power-down gating.
    """

    def __init__(self, num_layers: int = 8):
        self.num_layers = num_layers

        # Per-layer state
        self.temperatures: List[float] = [25.0] * num_layers
        self.refresh_multipliers: List[int] = [1] * num_layers
        self.effective_trefi: List[int] = [ThermalRefreshPolicy.NOMINAL_TREFI_CYCLES] * num_layers
        self.refresh_timers: List[int] = [ThermalRefreshPolicy.NOMINAL_TREFI_CYCLES] * num_layers
        self.cke_gated: List[bool] = [False] * num_layers

        # Telemetry statistics
        self.total_refreshes_issued: List[int] = [0] * num_layers
        self.cke_gated_cycles: List[int] = [0] * num_layers

    def update_temperatures(self, layer_temps: List[float]):
        """
        Update per-layer temperatures from the RC thermal solver and adjust
        refresh intervals and CKE thresholds.
        """
        for l in range(min(self.num_layers, len(layer_temps))):
            t = float(layer_temps[l])
            self.temperatures[l] = t
            mult = ThermalRefreshPolicy.get_multiplier(t)
            self.refresh_multipliers[l] = mult
            self.effective_trefi[l] = ThermalRefreshPolicy.get_effective_trefi(t)

    def set_layer_trefi(self, layer_id: int, multiplier: int):
        """Manually override refresh multiplier for a specific layer."""
        if 0 <= layer_id < self.num_layers:
            self.refresh_multipliers[layer_id] = multiplier
            self.effective_trefi[layer_id] = ThermalRefreshPolicy.NOMINAL_TREFI_CYCLES // multiplier

    def tick_cycle(self) -> List[int]:
        """
        Advance internal per-layer refresh timers by 1 cycle.
        Returns a list of layer IDs that require an immediate refresh command.
        """
        due_refreshes = []
        for l in range(self.num_layers):
            self.refresh_timers[l] -= 1
            if self.refresh_timers[l] <= 0:
                due_refreshes.append(l)
                self.refresh_timers[l] = self.effective_trefi[l]
                self.total_refreshes_issued[l] += 1
        return due_refreshes

    def get_status_summary(self) -> Dict[str, Any]:
        """Return snapshot summary of thermal controller state."""
        return {
            "temperatures": list(self.temperatures),
            "multipliers": list(self.refresh_multipliers),
            "effective_trefi": list(self.effective_trefi),
            "refreshes_issued": list(self.total_refreshes_issued),
        }
