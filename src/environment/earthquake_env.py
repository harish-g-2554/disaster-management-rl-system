"""
Earthquake Disaster Environment
Simulates earthquake scenarios with building collapse and aftershocks
"""

import numpy as np
from typing import Dict, Any, Optional
from .base_env import DisasterEnvironment
import logging

logger = logging.getLogger(__name__)


class EarthquakeEnvironment(DisasterEnvironment):
    """
    Earthquake disaster simulation with:
    - Building collapse modeling
    - Aftershock simulation
    - Structural damage zones
    - Trapped casualties
    """
    
    def __init__(self, config: Dict[str, Any], render_mode: Optional[str] = None):
        super().__init__(config, disaster_type="earthquake", render_mode=render_mode)
        
        # Earthquake-specific parameters
        self.scenario_config = config['scenarios']['earthquake']
        self.magnitude_range = self.scenario_config['magnitude_range']
        self.aftershock_probability = self.scenario_config['aftershock_probability']
        self.collapse_rate = self.scenario_config['building_collapse_rate']
        
        # Earthquake state
        self.magnitude = 0.0
        self.epicenter = None
        self.aftershocks = []
        self.building_map = None
        self.damage_zones = None
        
        logger.info(f"Initialized Earthquake environment with magnitude range {self.magnitude_range}")
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset earthquake scenario"""
        # Generate earthquake parameters BEFORE calling super().reset()
        # because super().reset() calls _get_info() which needs these values
        self.magnitude = np.random.uniform(*self.magnitude_range)
        
        if self.scenario_config['epicenter_random']:
            self.epicenter = np.array([
                np.random.randint(20, self.map_size[0] - 20),
                np.random.randint(20, self.map_size[1] - 20)
            ])
        else:
            self.epicenter = np.array(self.map_size) // 2
        
        # Initialize aftershocks list
        self.aftershocks = []
        
        # Now call parent reset
        obs, info = super().reset(seed=seed, options=options)
        
        # Generate building distribution
        self.building_map = self._generate_buildings()
        
        # Calculate initial damage zones
        self.disaster_intensity_map = self._calculate_damage_zones()
        
        # Generate casualties based on damage
        self.casualty_map = self._generate_earthquake_casualties()
        
        # Generate aftershocks
        self.aftershocks = self._generate_aftershocks()
        
        info['magnitude'] = float(self.magnitude)
        info['epicenter'] = self.epicenter.tolist()
        info['num_aftershocks'] = len(self.aftershocks)
        
        return self._get_observation(), info
    
    def _generate_buildings(self) -> np.ndarray:
        """Generate building density map"""
        buildings = np.zeros((*self.map_size, 1), dtype=np.float32)
        
        # Create urban zones with high building density
        num_urban_zones = np.random.randint(3, 6)
        
        for _ in range(num_urban_zones):
            center_x = np.random.randint(10, self.map_size[0] - 10)
            center_y = np.random.randint(10, self.map_size[1] - 10)
            radius = np.random.randint(8, 20)
            density = np.random.uniform(0.6, 1.0)
            
            for i in range(max(0, center_x - radius), min(self.map_size[0], center_x + radius)):
                for j in range(max(0, center_y - radius), min(self.map_size[1], center_y + radius)):
                    distance = np.sqrt((i - center_x)**2 + (j - center_y)**2)
                    if distance <= radius:
                        buildings[i, j, 0] = density * np.exp(-distance**2 / (2 * (radius/2)**2))
        
        return buildings
    
    def _calculate_damage_zones(self) -> np.ndarray:
        """Calculate earthquake damage intensity based on distance from epicenter"""
        damage = np.zeros((*self.map_size, 1), dtype=np.float32)
        
        # Create meshgrid for distance calculation
        x = np.arange(self.map_size[0])
        y = np.arange(self.map_size[1])
        X, Y = np.meshgrid(x, y, indexing='ij')
        
        # Calculate distance from epicenter
        distances = np.sqrt(
            (X - self.epicenter[0])**2 + 
            (Y - self.epicenter[1])**2
        )
        
        # Damage intensity decreases with distance (using modified Mercalli intensity)
        # Intensity = Magnitude - log10(distance) - offset
        max_distance = np.sqrt(self.map_size[0]**2 + self.map_size[1]**2)
        
        # Normalize magnitude to 0-1 scale
        normalized_magnitude = (self.magnitude - self.magnitude_range[0]) / (
            self.magnitude_range[1] - self.magnitude_range[0]
        )
        
        # Calculate intensity with exponential decay
        for i in range(self.map_size[0]):
            for j in range(self.map_size[1]):
                distance = distances[i, j]
                if distance == 0:
                    distance = 0.1  # Avoid division by zero
                
                # Intensity decreases logarithmically with distance
                intensity = normalized_magnitude * np.exp(-distance / (max_distance * 0.3))
                
                # Factor in building density
                building_factor = self.building_map[i, j, 0]
                
                # Calculate final damage
                damage[i, j, 0] = intensity * (0.5 + 0.5 * building_factor)
        
        return np.clip(damage, 0, 1)
    
    def _generate_earthquake_casualties(self) -> np.ndarray:
        """Generate casualties based on earthquake damage and building density"""
        casualties = np.zeros((*self.map_size, 1), dtype=np.float32)
        
        # Casualties proportional to damage intensity and building density
        for i in range(self.map_size[0]):
            for j in range(self.map_size[1]):
                damage = self.disaster_intensity_map[i, j, 0]
                buildings = self.building_map[i, j, 0]
                
                # Only severe damage causes casualties
                if damage > 0.3:
                    # Collapse probability
                    collapse_prob = self.collapse_rate * (damage - 0.3) / 0.7
                    
                    if np.random.random() < collapse_prob:
                        # Generate casualties
                        base_casualties = buildings * damage * 50
                        casualties[i, j, 0] = base_casualties * np.random.uniform(0.5, 1.5)
        
        return np.clip(casualties, 0, self.max_casualties / 10)
    
    def _generate_aftershocks(self) -> list:
        """Generate aftershock schedule"""
        aftershocks = []
        
        # Number of aftershocks depends on main magnitude
        max_aftershocks = int((self.magnitude - self.magnitude_range[0]) * 5)
        
        for _ in range(max_aftershocks):
            if np.random.random() < self.aftershock_probability:
                # Aftershock parameters
                time = np.random.randint(50, self.time_limit)
                magnitude = np.random.uniform(
                    self.magnitude - 2.0,
                    self.magnitude - 0.5
                )
                magnitude = max(magnitude, self.magnitude_range[0])
                
                # Location near original epicenter
                offset = np.random.randn(2) * 10
                location = self.epicenter + offset
                location = np.clip(location, [0, 0], [self.map_size[0]-1, self.map_size[1]-1])
                
                aftershocks.append({
                    'time': time,
                    'magnitude': magnitude,
                    'location': location.astype(int)
                })
        
        # Sort by time
        aftershocks.sort(key=lambda x: x['time'])
        
        return aftershocks
    
    def _update_disaster_spread(self):
        """Update earthquake effects including aftershocks"""
        # Check for aftershocks
        while self.aftershocks and self.aftershocks[0]['time'] <= self.current_step:
            aftershock = self.aftershocks.pop(0)
            self._apply_aftershock(aftershock)
            logger.info(f"Aftershock occurred at step {self.current_step}: magnitude {aftershock['magnitude']:.1f}")
        
        # Gradual structural weakening (damage persists and slightly increases)
        self.disaster_intensity_map = np.clip(
            self.disaster_intensity_map * 1.001,  # Slight increase
            0,
            1.0
        )
    
    def _apply_aftershock(self, aftershock: Dict):
        """Apply aftershock damage"""
        location = aftershock['location']
        magnitude = aftershock['magnitude']
        
        # Normalized magnitude
        norm_mag = (magnitude - self.magnitude_range[0]) / (
            self.magnitude_range[1] - self.magnitude_range[0]
        )
        
        # Calculate additional damage in radius
        radius = int(norm_mag * 20)
        
        for i in range(max(0, location[0] - radius), min(self.map_size[0], location[0] + radius)):
            for j in range(max(0, location[1] - radius), min(self.map_size[1], location[1] + radius)):
                distance = np.sqrt((i - location[0])**2 + (j - location[1])**2)
                
                if distance <= radius:
                    # Additional damage
                    additional_damage = norm_mag * 0.3 * np.exp(-distance / (radius * 0.5))
                    self.disaster_intensity_map[i, j, 0] = min(
                        1.0,
                        self.disaster_intensity_map[i, j, 0] + additional_damage
                    )
                    
                    # Additional casualties
                    if self.disaster_intensity_map[i, j, 0] > 0.5 and self.building_map[i, j, 0] > 0.3:
                        new_casualties = additional_damage * self.building_map[i, j, 0] * 10
                        self.casualty_map[i, j, 0] = min(
                            self.max_casualties / 10,
                            self.casualty_map[i, j, 0] + new_casualties
                        )
    
    def _get_info(self) -> Dict:
        """Extended info for earthquake"""
        info = super()._get_info()
        info.update({
            'magnitude': float(self.magnitude) if self.magnitude is not None else 0.0,
            'epicenter': self.epicenter.tolist() if self.epicenter is not None else [0, 0],
            'remaining_aftershocks': len(self.aftershocks) if self.aftershocks is not None else 0,
            'avg_building_damage': float(np.mean(self.disaster_intensity_map)) if self.disaster_intensity_map is not None else 0.0
        })
        return info
