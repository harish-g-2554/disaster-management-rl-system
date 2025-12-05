"""
Pandemic Disaster Environment
Simulates disease outbreak with transmission and containment
"""

import numpy as np
from typing import Dict, Any, Optional
from .base_env import DisasterEnvironment
import logging

logger = logging.getLogger(__name__)


class PandemicEnvironment(DisasterEnvironment):
    """
    Pandemic disaster simulation with:
    - Disease transmission (S IR model)
    - Contact tracing
    - Quarantine zones
    - Medical resource allocation
    """
    
    def __init__(self, config: Dict[str, Any], render_mode: Optional[str] = None):
        super().__init__(config, disaster_type="pandemic", render_mode=render_mode)
        
        self.scenario_config = config['scenarios']['pandemic']
        self.infection_rate = self.scenario_config['infection_rate']
        self.recovery_rate = self.scenario_config['recovery_rate']
        self.mortality_rate = self.scenario_config['mortality_rate']
        self.incubation_period = self.scenario_config['incubation_period']
        self.initial_infected = self.scenario_config['initial_infected']
        
        # Pandemic state
        self.susceptible_map = None
        self.infected_map = None
        self.recovered_map = None
        self.deceased_map = None
        self.infection_time_map = None
        
        logger.info(f"Initialized Pandemic environment with infection rate {self.infection_rate}")
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset pandemic scenario"""
        obs, info = super().reset(seed=seed, options=options)
        
        # Initialize population
        total_population = 1000
        population_density = self._generate_population_density(total_population)
        
        # Initialize SIRD model
        self.susceptible_map = population_density.copy()
        self.infected_map = np.zeros((*self.map_size, 1), dtype=np.float32)
        self.recovered_map = np.zeros((*self.map_size, 1), dtype=np.float32)
        self.deceased_map = np.zeros((*self.map_size, 1), dtype=np.float32)
        self.infection_time_map = np.zeros((*self.map_size, 1), dtype=np.float32)
        
        # Place initial infected individuals
        for _ in range(self.initial_infected):
            x = np.random.randint(0, self.map_size[0])
            y = np.random.randint(0, self.map_size[1])
            
            if self.susceptible_map[x, y, 0] > 0:
                self.susceptible_map[x, y, 0] -= 1
                self.infected_map[x, y, 0] += 1
                self.infection_time_map[x, y, 0] = self.current_step
        
        # Disaster intensity = infection rate
        self.disaster_intensity_map = np.clip(
            self.infected_map / (population_density + 1e-6),
            0, 1
        )
        
        # Casualties = infected requiring hospitalization
        self.casualty_map = self.infected_map * 0.2  # 20% require hospital
        
        info['total_population'] = int(np.sum(population_density))
        info['initial_infected'] = self.initial_infected
        
        return self._get_observation(), info
    
    def _generate_population_density(self, total_population: int) -> np.ndarray:
        """Generate population density map"""
        population = np.zeros((*self.map_size, 1), dtype=np.float32)
        
        # Create population centers (cities, towns)
        num_centers = np.random.randint(5, 15)
        
        for _ in range(num_centers):
            x = np.random.randint(0, self.map_size[0])
            y = np.random.randint(0, self.map_size[1])
            center_population = np.random.uniform(20, 100)
            radius = np.random.randint(5, 15)
            
            for i in range(max(0, x - radius), min(self.map_size[0], x + radius)):
                for j in range(max(0, y - radius), min(self.map_size[1], y + radius)):
                    dist = np.sqrt((i-x)**2 + (j-y)**2)
                    if dist <= radius:
                        density = center_population * np.exp(-dist**2 / (2 * (radius/2)**2))
                        population[i, j, 0] += density
        
        # Normalize to total population
        current_total = np.sum(population)
        if current_total > 0:
            population = population * (total_population / current_total)
        
        return population
    
    def _update_disaster_spread(self):
        """Simulate disease transmission using SIRD model"""
        new_susceptible = self.susceptible_map.copy()
        new_infected = self.infected_map.copy()
        new_recovered = self.recovered_map.copy()
        new_deceased = self.deceased_map.copy()
        
        for i in range(self.map_size[0]):
            for j in range(self.map_size[1]):
                S = self.susceptible_map[i, j, 0]
                I = self.infected_map[i, j, 0]
                R = self.recovered_map[i, j, 0]
                N = S + I + R + self.deceased_map[i, j, 0]
                
                if N < 0.1:
                    continue
                
                # Get infected neighbors for transmission
                infected_neighbors = 0
                neighbor_cells = [
                    (i-1, j), (i+1, j), (i, j-1), (i, j+1),
                    (i-1, j-1), (i-1, j+1), (i+1, j-1), (i+1, j+1)
                ]
                
                for ni, nj in neighbor_cells:
                    if 0 <= ni < self.map_size[0] and 0 <= nj < self.map_size[1]:
                        infected_neighbors += self.infected_map[ni, nj, 0]
                
                # Transmission: S -> I
                if S > 0 and infected_neighbors > 0:
                    transmission_prob = 1 - np.exp(-self.infection_rate * infected_neighbors / N)
                    new_infections = S * transmission_prob
                    
                    new_susceptible[i, j, 0] -= new_infections
                    new_infected[i, j, 0] += new_infections
                    
                    if new_infections > 0:
                        self.infection_time_map[i, j, 0] = self.current_step
                
                # Recovery: I -> R
                if I > 0:
                    # Check infection duration
                    infection_duration = self.current_step - self.infection_time_map[i, j, 0]
                    
                    if infection_duration >= self.incubation_period:
                        recoveries = I * self.recovery_rate
                        deaths = I * self.mortality_rate
                        
                        new_infected[i, j, 0] -= (recoveries + deaths)
                        new_recovered[i, j, 0] += recoveries
                        new_deceased[i, j, 0] += deaths
                        
                        # Update casualties lost
                        self.total_casualties_lost += int(deaths)
        
        # Update maps
        self.susceptible_map = np.maximum(0, new_susceptible)
        self.infected_map = np.maximum(0, new_infected)
        self.recovered_map = np.maximum(0, new_recovered)
        self.deceased_map = np.maximum(0, new_deceased)
        
        # Update disaster intensity
        total_population = (
            self.susceptible_map + self.infected_map + 
            self.recovered_map + self.deceased_map
        )
        self.disaster_intensity_map = np.clip(
            self.infected_map / (total_population + 1e-6),
            0, 1
        )
        
        # Update casualties (hospitalized patients)
        self.casualty_map = self.infected_map * 0.2
    
    def _execute_rescue(self, resource_id: int, location: np.ndarray, priority: int):
        """Override rescue for medical treatment"""
        x, y = int(location[0]), int(location[1])
        
        # Check if resource is at target location
        resource_loc = self.resource_locations[resource_id].astype(int)
        if not np.array_equal(resource_loc, [x, y]):
            return 0, 0.0
        
        # Medical treatment increases recovery rate
        if resource_id < self.num_ambulances:  # Ambulances provide medical care
            infected = self.infected_map[x, y, 0]
            
            if infected > 0:
                # Treat patients (increase recovery)
                treatment_capacity = 5.0
                treated = min(infected, treatment_capacity)
                
                # Move from infected to recovered
                self.infected_map[x, y, 0] -= treated
                self.recovered_map[x, y, 0] += treated
                
                # Update casualties
                self.casualty_map[x, y, 0] = max(0, self.infected_map[x, y, 0] * 0.2)
                
                # Calculate efficiency
                efficiency = treated / treatment_capacity
                
                return int(treated), efficiency
        
        return 0, 0.0
    
    def _get_info(self) -> Dict:
        """Extended info for pandemic"""
        info = super()._get_info()
        
        # Check if maps are initialized
        if (self.susceptible_map is not None and self.infected_map is not None and 
            self.recovered_map is not None and self.deceased_map is not None):
            
            total_pop = np.sum(
                self.susceptible_map + self.infected_map + 
                self.recovered_map + self.deceased_map
            )
            
            info.update({
                'susceptible': int(np.sum(self.susceptible_map)),
                'infected': int(np.sum(self.infected_map)),
                'recovered': int(np.sum(self.recovered_map)),
                'deceased': int(np.sum(self.deceased_map)),
                'infection_rate': float(np.sum(self.infected_map) / total_pop) if total_pop > 0 else 0.0
            })
        else:
            # Default values if not yet initialized
            info.update({
                'susceptible': 0,
                'infected': 0,
                'recovered': 0,
                'deceased': 0,
                'infection_rate': 0.0
            })
        return info


# Export all environments
__all__ = [
    'DisasterEnvironment',
    'EarthquakeEnvironment', 
    'FloodEnvironment',
    'FireEnvironment',
    'PandemicEnvironment'
]
