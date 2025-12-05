"""
Flood Disaster Environment
Simulates flood scenarios with water propagation and terrain effects
"""

import numpy as np
from typing import Dict, Any, Optional
from .base_env import DisasterEnvironment
import logging

logger = logging.getLogger(__name__)


class FloodEnvironment(DisasterEnvironment):
    """
    Flood disaster simulation with:
    - Water level propagation
    - Terrain-based flow
    - Drainage simulation
    - Stranded population rescue
    """
    
    def __init__(self, config: Dict[str, Any], render_mode: Optional[str] = None):
        super().__init__(config, disaster_type="flood", render_mode=render_mode)
        
        # Flood-specific parameters
        self.scenario_config = config['scenarios']['flood']
        self.water_level_range = self.scenario_config['water_level_range']
        self.spread_rate = self.scenario_config['spread_rate']
        self.drainage_rate = self.scenario_config['drainage_rate']
        self.terrain_based = self.scenario_config['terrain_based']
        
        # Flood state
        self.water_level_map = None
        self.terrain_elevation = None
        self.source_locations = []
        
        logger.info(f"Initialized Flood environment with water level range {self.water_level_range}")
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset flood scenario"""
        obs, info = super().reset(seed=seed, options=options)
        
        # Generate terrain elevation
        if self.terrain_based:
            self.terrain_elevation = self._generate_terrain()
        else:
            self.terrain_elevation = np.zeros((*self.map_size, 1), dtype=np.float32)
        
        # Initialize water sources (rivers, burst dams, etc.)
        self.source_locations = self._generate_water_sources()
        
        # Initialize water level map
        self.water_level_map = np.zeros((*self.map_size, 1), dtype=np.float32)
        for source in self.source_locations:
            x, y, initial_level = source
            self.water_level_map[x, y, 0] = initial_level
        
        # Set disaster intensity map to water levels
        self.disaster_intensity_map = np.clip(
            self.water_level_map / self.water_level_range[1],
            0, 1
        )
        
        # Generate casualties (people trapped in flooded areas)
        self.casualty_map = self._generate_flood_casualties()
        
        info['water_sources'] = len(self.source_locations)
        info['avg_elevation'] = float(np.mean(self.terrain_elevation))
        
        return self._get_observation(), info
    
    def _generate_terrain(self) -> np.ndarray:
        """Generate realistic terrain with valleys and hills"""
        terrain = np.zeros((*self.map_size, 1), dtype=np.float32)
        
        # Create base terrain using Perlin-like noise
        # Simplified version: use multiple frequency layers
        for octave in range(4):
            frequency = 2 ** octave
            amplitude = 1.0 / (2 ** octave)
            
            # Generate random pattern for this octave
            for i in range(0, self.map_size[0], max(1, self.map_size[0] // (4 * frequency))):
                for j in range(0, self.map_size[1], max(1, self.map_size[1] // (4 * frequency))):
                    value = np.random.uniform(-1, 1) * amplitude
                    
                    # Interpolate to nearby cells
                    radius = max(1, self.map_size[0] // (4 * frequency))
                    for di in range(-radius, radius):
                        for dj in range(-radius, radius):
                            ni, nj = i + di, j + dj
                            if 0 <= ni < self.map_size[0] and 0 <= nj < self.map_size[1]:
                                dist = np.sqrt(di**2 + dj**2)
                                if dist <= radius:
                                    weight = 1.0 - (dist / radius)
                                    terrain[ni, nj, 0] += value * weight
        
        # Normalize to 0-10 meters elevation
        terrain = (terrain - terrain.min()) / (terrain.max() - terrain.min()) * 10.0
        
        return terrain
    
    def _generate_water_sources(self) -> list:
        """Generate water source locations"""
        sources = []
        num_sources = np.random.randint(2, 5)
        
        for _ in range(num_sources):
            x = np.random.randint(0, self.map_size[0])
            y = np.random.randint(0, self.map_size[1])
            initial_level = np.random.uniform(*self.water_level_range)
            sources.append((x, y, initial_level))
        
        return sources
    
    def _generate_flood_casualties(self) -> np.ndarray:
        """Generate casualties in flooded areas"""
        casualties = np.zeros((*self.map_size, 1), dtype=np.float32)
        
        # Population density (higher in lower elevations - valleys)
        population_density = 1.0 - (self.terrain_elevation / 10.0)
        
        # Casualties in flooded areas
        flooded_areas = self.disaster_intensity_map > 0.2
        
        # Generate casualties proportional to water level and population
        casualties = (
            flooded_areas * 
            self.disaster_intensity_map * 
            population_density * 
            30.0  # Base casualty count
        )
        
        # Add randomness
        casualties *= np.random.uniform(0.5, 1.5, casualties.shape)
        
        return np.clip(casualties, 0, self.max_casualties / 10)
    
    def _update_disaster_spread(self):
        """Simulate water propagation based on terrain"""
        new_water_level = self.water_level_map.copy()
        
        # Water flows from high to low elevation
        for i in range(1, self.map_size[0] - 1):
            for j in range(1, self.map_size[1] - 1):
                current_water = self.water_level_map[i, j, 0]
                current_elevation = self.terrain_elevation[i, j, 0]
                current_total_height = current_water + current_elevation
                
                if current_water > 0.1:
                    # Check 4 neighbors
                    neighbors = [
                        (i-1, j), (i+1, j), (i, j-1), (i, j+1)
                    ]
                    
                    for ni, nj in neighbors:
                        if 0 <= ni < self.map_size[0] and 0 <= nj < self.map_size[1]:
                            neighbor_elevation = self.terrain_elevation[ni, nj, 0]
                            neighbor_water = self.water_level_map[ni, nj, 0]
                            neighbor_total_height = neighbor_water + neighbor_elevation
                            
                            # Water flows downhill
                            if current_total_height > neighbor_total_height:
                                # Calculate flow amount
                                height_diff = current_total_height - neighbor_total_height
                                flow_amount = min(
                                    current_water * self.spread_rate,
                                    height_diff * 0.5
                                )
                                
                                # Transfer water
                                new_water_level[i, j, 0] -= flow_amount / 4
                                new_water_level[ni, nj, 0] += flow_amount / 4
        
        # Apply drainage
        new_water_level = np.maximum(
            0,
            new_water_level - self.drainage_rate
        )
        
        # Add water from sources
        for x, y, level in self.source_locations:
            new_water_level[x, y, 0] = min(
                self.water_level_range[1],
                new_water_level[x, y, 0] + level * 0.01
            )
        
        self.water_level_map = new_water_level
        
        # Update disaster intensity
        self.disaster_intensity_map = np.clip(
            self.water_level_map / self.water_level_range[1],
            0, 1
        )
    
    def _get_info(self) -> Dict:
        """Extended info for flood"""
        info = super()._get_info()
        
        # Check if water_level_map is initialized
        if self.water_level_map is not None:
            info.update({
                'avg_water_level': float(np.mean(self.water_level_map)),
                'max_water_level': float(np.max(self.water_level_map)),
                'flooded_area': float(np.sum(self.water_level_map > 0.5) / (self.map_size[0] * self.map_size[1]))
            })
        else:
            # Default values if not yet initialized
            info.update({
                'avg_water_level': 0.0,
                'max_water_level': 0.0,
                'flooded_area': 0.0
            })
        return info


class FireEnvironment(DisasterEnvironment):
    """
    Fire disaster simulation with:
    - Fire spread based on wind
    - Fuel consumption
    - Extinguishing operations
    - Smoke and visibility effects
    """
    
    def __init__(self, config: Dict[str, Any], render_mode: Optional[str] = None):
        super().__init__(config, disaster_type="fire", render_mode=render_mode)
        
        self.scenario_config = config['scenarios']['fire']
        self.ignition_points = self.scenario_config['ignition_points']
        self.wind_speed_range = self.scenario_config['wind_speed_range']
        self.spread_probability = self.scenario_config['spread_probability']
        self.extinguish_rate = self.scenario_config['extinguish_rate']
        
        # Fire state
        self.fire_intensity_map = None
        self.fuel_map = None
        self.wind_vector = None
        self.ignition_locations = []
        
        logger.info(f"Initialized Fire environment with {self.ignition_points} ignition points")
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset fire scenario"""
        obs, info = super().reset(seed=seed, options=options)
        
        # Generate fuel distribution (vegetation, buildings)
        self.fuel_map = self._generate_fuel_map()
        
        # Generate wind conditions
        wind_speed = np.random.uniform(*self.wind_speed_range)
        wind_direction = np.random.uniform(0, 2 * np.pi)
        self.wind_vector = np.array([
            wind_speed * np.cos(wind_direction),
            wind_speed * np.sin(wind_direction)
        ])
        
        # Initialize ignition points
        num_ignitions = np.random.randint(*self.ignition_points)
        self.ignition_locations = []
        self.fire_intensity_map = np.zeros((*self.map_size, 1), dtype=np.float32)
        
        for _ in range(num_ignitions):
            x = np.random.randint(10, self.map_size[0] - 10)
            y = np.random.randint(10, self.map_size[1] - 10)
            self.ignition_locations.append((x, y))
            self.fire_intensity_map[x, y, 0] = 1.0
        
        self.disaster_intensity_map = self.fire_intensity_map.copy()
        
        # Generate casualties
        self.casualty_map = self._generate_fire_casualties()
        
        info['wind_speed'] = float(wind_speed)
        info['wind_direction'] = float(np.degrees(wind_direction))
        info['ignition_points'] = len(self.ignition_locations)
        
        return self._get_observation(), info
    
    def _generate_fuel_map(self) -> np.ndarray:
        """Generate fuel distribution map"""
        fuel = np.random.uniform(0.3, 1.0, (*self.map_size, 1)).astype(np.float32)
        
        # Create fuel-poor zones (roads, water bodies)
        num_zones = np.random.randint(5, 10)
        for _ in range(num_zones):
            x = np.random.randint(0, self.map_size[0])
            y = np.random.randint(0, self.map_size[1])
            radius = np.random.randint(3, 10)
            
            for i in range(max(0, x - radius), min(self.map_size[0], x + radius)):
                for j in range(max(0, y - radius), min(self.map_size[1], y + radius)):
                    dist = np.sqrt((i-x)**2 + (j-y)**2)
                    if dist <= radius:
                        fuel[i, j, 0] *= (dist / radius) * 0.5
        
        return fuel
    
    def _generate_fire_casualties(self) -> np.ndarray:
        """Generate casualties in fire zones"""
        casualties = np.zeros((*self.map_size, 1), dtype=np.float32)
        
        # Casualties near ignition points
        for x, y in self.ignition_locations:
            radius = 15
            for i in range(max(0, x - radius), min(self.map_size[0], x + radius)):
                for j in range(max(0, y - radius), min(self.map_size[1], y + radius)):
                    dist = np.sqrt((i-x)**2 + (j-y)**2)
                    if dist <= radius:
                        intensity = np.exp(-dist / 5.0)
                        casualties[i, j, 0] += intensity * 20 * self.fuel_map[i, j, 0]
        
        return np.clip(casualties, 0, self.max_casualties / 10)
    
    def _update_disaster_spread(self):
        """Simulate fire spread with wind effects"""
        new_fire = self.fire_intensity_map.copy()
        
        # Fire spreads to neighbors
        for i in range(1, self.map_size[0] - 1):
            for j in range(1, self.map_size[1] - 1):
                if self.fire_intensity_map[i, j, 0] > 0.1:
                    # Fuel consumption
                    fuel_consumed = min(0.05, self.fuel_map[i, j, 0])
                    self.fuel_map[i, j, 0] -= fuel_consumed
                    
                    # Fire dies if no fuel
                    if self.fuel_map[i, j, 0] < 0.1:
                        new_fire[i, j, 0] *= 0.5
                        continue
                    
                    # Spread to neighbors (wind effect)
                    neighbors = [
                        (i-1, j, -1, 0), (i+1, j, 1, 0),
                        (i, j-1, 0, -1), (i, j+1, 0, 1),
                        (i-1, j-1, -1, -1), (i-1, j+1, -1, 1),
                        (i+1, j-1, 1, -1), (i+1, j+1, 1, 1)
                    ]
                    
                    for ni, nj, dx, dy in neighbors:
                        if 0 <= ni < self.map_size[0] and 0 <= nj < self.map_size[1]:
                            if self.fuel_map[ni, nj, 0] > 0.2:
                                # Wind influence
                                wind_influence = (
                                    dx * self.wind_vector[0] + 
                                    dy * self.wind_vector[1]
                                ) / 10.0
                                wind_influence = max(0, wind_influence)
                                
                                # Spread probability
                                spread_prob = (
                                    self.spread_probability * 
                                    self.fuel_map[ni, nj, 0] *
                                    (1.0 + wind_influence)
                                )
                                
                                if np.random.random() < spread_prob:
                                    spread_intensity = self.fire_intensity_map[i, j, 0] * 0.8
                                    new_fire[ni, nj, 0] = max(
                                        new_fire[ni, nj, 0],
                                        spread_intensity
                                    )
        
        self.fire_intensity_map = new_fire
        self.disaster_intensity_map = self.fire_intensity_map.copy()
    
    def _execute_rescue(self, resource_id: int, location: np.ndarray, priority: int):
        """Override rescue to include fire extinguishing"""
        rescued, efficiency = super()._execute_rescue(resource_id, location, priority)
        
        # Fire trucks can extinguish fires
        if resource_id >= self.num_ambulances and resource_id < self.num_ambulances + self.num_fire_trucks:
            x, y = int(location[0]), int(location[1])
            resource_loc = self.resource_locations[resource_id].astype(int)
            
            if np.array_equal(resource_loc, [x, y]):
                # Extinguish fire in area
                radius = 2
                for i in range(max(0, x-radius), min(self.map_size[0], x+radius+1)):
                    for j in range(max(0, y-radius), min(self.map_size[1], y+radius+1)):
                        self.fire_intensity_map[i, j, 0] *= (1.0 - self.extinguish_rate)
                        self.disaster_intensity_map[i, j, 0] *= (1.0 - self.extinguish_rate)
        
        return rescued, efficiency
    
    def _get_info(self) -> Dict:
        """Extended info for fire"""
        info = super()._get_info()
        
        # Check if fire_intensity_map is initialized
        if self.fire_intensity_map is not None and self.fuel_map is not None:
            info.update({
                'fire_area': float(np.sum(self.fire_intensity_map > 0.1) / (self.map_size[0] * self.map_size[1])),
                'avg_fire_intensity': float(np.mean(self.fire_intensity_map[self.fire_intensity_map > 0])) if np.any(self.fire_intensity_map > 0) else 0.0,
                'remaining_fuel': float(np.mean(self.fuel_map))
            })
        else:
            # Default values if not yet initialized
            info.update({
                'fire_area': 0.0,
                'avg_fire_intensity': 0.0,
                'remaining_fuel': 1.0
            })
        return info
