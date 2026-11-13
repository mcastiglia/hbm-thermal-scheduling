"""
tpamap_hbm.py — Thermally-Protected Address Mapper for HBM3/4 (TPAMAP)
======================================================================
Implements dynamic hot-bank/hot-layer remapping (Pillar 3):
- Continuously monitors the 3D temperature mesh across the 8 layers x 4 bank groups.
- When a bank-group node exceeds a thermal threshold (or diverges from stack average),
  requests targeting that hot bank group are dynamically remapped to the coolest
  available bank group in a lower/cooler layer.
- Guard condition: Target layer must be at least 3.0 °C cooler than source,
  and target temperature must remain under 75.0 °C to prevent cascading hotspot migration.

EEL 6938 — HBM Thermal Scheduler
Michael Castiglia & Gabriel Martin | Fall 2026 | UCF
"""

from typing import Dict, Tuple, List, Optional
import numpy as np


class ThermallyProtectedAddressMapper:
    """
    Dynamic spatial address remapper that redirects accesses away from
    thermally-stressed bank groups toward cooler stack regions.
    """

    def __init__(
        self,
        num_layers: int = 8,
        num_bgs: int = 4,
        hotspot_threshold_C: float = 75.0,
        gradient_threshold_C: float = 3.0,
        destination_max_C: float = 75.0,
        min_cooling_delta_C: float = 3.0,
    ):
        self.num_layers = num_layers
        self.num_bgs = num_bgs
        self.hotspot_threshold_C = hotspot_threshold_C
        self.gradient_threshold_C = gradient_threshold_C
        self.destination_max_C = destination_max_C
        self.min_cooling_delta_C = min_cooling_delta_C

        # Remap table: (src_layer, src_bg) -> (dst_layer, dst_bg)
        self.remap_table: Dict[Tuple[int, int], Tuple[int, int]] = {}

        # Statistics
        self.total_remapped_accesses = 0
        self.active_remaps_count = 0

    def update_remap_table(self, dram_mesh_temps: np.ndarray):
        """
        Build temperature-aware remapping rules.

        A destination must:
        - Not be a hot source
        - Not already be used as a remapping destination
        - Be cooler by the configured minimum delta
        - Be below the configured destination temperature limit
        """
        mesh = np.asarray(dram_mesh_temps, dtype=np.float64)

        if mesh.shape != (self.num_layers, self.num_bgs):
            raise ValueError(
                f"Expected mesh shape ({self.num_layers}, {self.num_bgs}), got {mesh.shape}"
            )

        mean_temp = float(np.mean(mesh))
        self.remap_table.clear()

        # Identify every hot source before choosing destinations.
        hot_sources = []

        for layer in range(self.num_layers):
            for bg in range(self.num_bgs):
                temp = float(mesh[layer, bg])

                is_hot = (
                    temp >= self.hotspot_threshold_C
                    or (temp - mean_temp) >= self.gradient_threshold_C
                )

                if is_hot:
                    hot_sources.append((layer, bg, temp))

        hot_source_keys = {
            (layer, bg) for layer, bg, _ in hot_sources
        }

        # Choose the hottest source first.
        hot_sources.sort(key=lambda item: item[2], reverse=True)

        # Find cooler destinations that are not themselves hot.
        cool_targets = []

        for layer in range(self.num_layers):
            for bg in range(self.num_bgs):
                key = (layer, bg)
                temp = float(mesh[layer, bg])

                if (
                    key not in hot_source_keys
                    and temp < self.destination_max_C
                ):
                    cool_targets.append((layer, bg, temp))

        # Prioritize the coolest eligible destinations.
        cool_targets.sort(key=lambda item: item[2])

        used_destinations = set()

        for src_layer, src_bg, src_temp in hot_sources:
            for dst_layer, dst_bg, dst_temp in cool_targets:
                destination = (dst_layer, dst_bg)

                if destination in used_destinations:
                    continue

                cooling_delta = src_temp - dst_temp

                if cooling_delta < self.min_cooling_delta_C:
                    continue

                self.remap_table[(src_layer, src_bg)] = destination
                used_destinations.add(destination)
                break

        self.active_remaps_count = len(self.remap_table)

    def remap(self, layer: int, bg: int) -> Tuple[int, int]:
        """
        Remap an access from (layer, bg) to (new_layer, new_bg) if an active
        remap rule exists.
        """
        key = (layer, bg)
        if key in self.remap_table:
            self.total_remapped_accesses += 1
            return self.remap_table[key]
        return layer, bg

    def get_remap_statistics(self) -> dict:
        """
        Return diagnostic information about active remapping rules.
        Does not modify the remapping behavior.
        """
        destination_sources = {}

        for src, dst in self.remap_table.items():
            destination_sources.setdefault(dst, []).append(src)

        return {
            "active_rules": len(self.remap_table),
            "unique_destinations": len(destination_sources),
            "destination_collisions": sum(
                max(0, len(sources) - 1)
                for sources in destination_sources.values()
            ),
            "self_mappings": sum(
                1 for src, dst in self.remap_table.items()
                if src == dst
            ),
            "mapping_into_source": sum(
                1 for dst in self.remap_table.values()
                if dst in self.remap_table
            ),
            "mapping_table": dict(self.remap_table),
        }
    
    def clear(self):
        """Clear all active remap rules."""
        self.remap_table.clear()
        self.active_remaps_count = 0
