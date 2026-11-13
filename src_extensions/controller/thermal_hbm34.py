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
    """Determine refresh frequency from configurable temperature thresholds."""

    NOMINAL_TREFI_CYCLES = 7800
    THRESHOLD_WARM_C = 70.0
    THRESHOLD_HOT_C = 80.0

    def __init__(
        self,
        threshold_warm_C=70.0,
        threshold_hot_C=80.0,
    ):
        if threshold_hot_C <= threshold_warm_C:
            raise ValueError(
                "Hot threshold must be greater than warm threshold"
            )

        self.threshold_warm_C = threshold_warm_C
        self.threshold_hot_C = threshold_hot_C

    def get_multiplier(self, temp_C):
        if temp_C >= self.threshold_hot_C:
            return 4
        elif temp_C >= self.threshold_warm_C:
            return 2
        return 1

    def get_effective_trefi(self, temp_C):
        return self.NOMINAL_TREFI_CYCLES // self.get_multiplier(temp_C)


class ThermalCKEGating:
    """Choose an idle-cycle threshold based on temperature."""

    def __init__(self, refresh_policy=None):
        self.refresh_policy = (
            refresh_policy
            if refresh_policy is not None
            else ThermalRefreshPolicy()
        )

    def get_idle_threshold(self, temp_C):
        multiplier = self.refresh_policy.get_multiplier(temp_C)

        if multiplier == 4:
            return 2
        elif multiplier == 2:
            return 8
        return 32


class ThermalAwareController:
    """
    Thermal-Aware Controller extension that tracks per-layer temperatures,
    schedules per-layer refresh intervals, and manages CKE power-down gating.
    """

    def __init__(self, num_layers: int = 8, threshold_warm_C: float = 70.0, threshold_hot_C: float = 80.0,):
        self.num_layers = num_layers

        self.refresh_policy = ThermalRefreshPolicy(
            threshold_warm_C=threshold_warm_C,
            threshold_hot_C=threshold_hot_C,
        )
        self.cke_policy = ThermalCKEGating(self.refresh_policy)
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
            mult = self.refresh_policy.get_multiplier(t)
            self.refresh_multipliers[l] = mult
            self.effective_trefi[l] = (self.refresh_policy.get_effective_trefi(t))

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
