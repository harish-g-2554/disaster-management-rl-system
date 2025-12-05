"""
Base Disaster Environment
OpenAI Gym compatible environment for disaster simulation
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


class DisasterEnvironment(gym.Env):
    """
    Base class for all disaster simulation environments.
    
    State Space:
        - Map grid with disaster intensity
        - Resource locations and availability
        - Casualty locations and severity
        - Time elapsed
        - Resource capacity remaining
        
    Action Space:
        - Allocate resource to location (discrete or continuous)
        - Prioritize areas (multi-discrete)
        - Request additional resources (binary)
        
    Reward:
        - Lives saved: +100 per casualty rescued
        - Lives lost: -200 per casualty death
        - Response time: -1 per timestep delay
        - Resource efficiency: +10 for optimal usage
    """
    
    metadata = {'render.modes': ['human', 'rgb_array']}
    
    def __init__(
        self,
        config: Dict[str, Any],
        disaster_type: str = "generic",
        render_mode: Optional[str] = None
    ):
        super().__init__()
        
        self.config = config
        self.disaster_type = disaster_type
        self.render_mode = render_mode
        
        # Environment parameters
        self.map_size = tuple(config['environment']['map_size'])
        self.cell_size = config['environment']['cell_size_meters']
        self.time_limit = config['environment']['time_limit']
        self.max_casualties = config['environment']['max_casualties']
        
        # Resources
        self.num_ambulances = config['environment']['num_resources']['ambulances']
        self.num_fire_trucks = config['environment']['num_resources']['fire_trucks']
        self.num_rescue_teams = config['environment']['num_resources']['rescue_teams']
        self.total_resources = self.num_ambulances + self.num_fire_trucks + self.num_rescue_teams
        
        # Reward configuration
        self.reward_config = config['rewards']
        
        # State tracking
        self.current_step = 0
        self.total_casualties_saved = 0
        self.total_casualties_lost = 0
        self.disaster_intensity_map = None
        self.casualty_map = None
        self.resource_locations = None
        self.resource_availability = None
        
        # Define observation space
        # [disaster_map, casualty_map, resource_positions, resource_availability, time_remaining]
        self.observation_space = spaces.Dict({
            'disaster_map': spaces.Box(
                low=0.0, high=1.0, 
                shape=(*self.map_size, 1), 
                dtype=np.float32
            ),
            'casualty_map': spaces.Box(
                low=0, high=self.max_casualties,
                shape=(*self.map_size, 1),
                dtype=np.float32
            ),
            'resource_positions': spaces.Box(
                low=0, high=max(self.map_size),
                shape=(self.total_resources, 2),
                dtype=np.float32
            ),
            'resource_availability': spaces.MultiBinary(self.total_resources),
            'time_remaining': spaces.Box(
                low=0, high=self.time_limit,
                shape=(1,),
                dtype=np.float32
            ),
            'resource_capacity': spaces.Box(
                low=0, high=100,
                shape=(self.total_resources,),
                dtype=np.float32
            )
        })
        
        # Define action space
        # Action: [resource_id, target_x, target_y, priority_level]
        # Using MultiDiscrete to be compatible with PPO
        self.action_space = spaces.MultiDiscrete([
            self.total_resources,  # resource_id
            self.map_size[0],      # target_x
            self.map_size[1],      # target_y
            5                       # priority (0-4)
        ])
        
        logger.info(f"Initialized {disaster_type} environment with map size {self.map_size}")
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[Dict, Dict]:
        """Reset environment to initial state"""
        super().reset(seed=seed)
        
        # Reset state
        self.current_step = 0
        self.total_casualties_saved = 0
        self.total_casualties_lost = 0
        
        # Initialize disaster map (to be overridden by subclasses)
        self.disaster_intensity_map = np.zeros((*self.map_size, 1), dtype=np.float32)
        
        # Initialize casualties randomly
        self.casualty_map = self._generate_casualties()
        
        # Initialize resource locations
        self.resource_locations = self._initialize_resource_locations()
        self.resource_availability = np.ones(self.total_resources, dtype=np.int8)
        self.resource_capacity = np.ones(self.total_resources, dtype=np.float32) * 100.0
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, bool, Dict]:
        """Execute one timestep"""
        # Parse MultiDiscrete action [resource_id, target_x, target_y, priority]
        resource_id = int(action[0])
        target_location = np.array([action[1], action[2]], dtype=int)
        priority = int(action[3])
        
        reward = 0.0
        
        # Step penalty to encourage efficiency
        reward += self.reward_config['step_penalty']
        
        # Check if resource is available
        if self.resource_availability[resource_id] == 0:
            reward += self.reward_config['idle_resource_penalty']
        else:
            # Move resource to target location
            self._move_resource(resource_id, target_location)
            
            # Execute rescue operation
            rescued, efficiency = self._execute_rescue(resource_id, target_location, priority)
            
            # Calculate rewards
            reward += rescued * self.reward_config['casualty_saved']
            reward += efficiency * self.reward_config['resource_efficiency']
            
            self.total_casualties_saved += rescued
        
        # Update disaster spread
        self._update_disaster_spread()
        
        # Update casualties
        casualties_lost = self._update_casualties()
        self.total_casualties_lost += casualties_lost
        reward += casualties_lost * self.reward_config['casualty_lost']
        
        # Update time
        self.current_step += 1
        
        # Check termination conditions
        terminated = self._check_termination()
        truncated = self.current_step >= self.time_limit
        
        # Bonus for disaster containment
        if terminated and np.sum(self.casualty_map) == 0:
            reward += self.reward_config['disaster_contained']
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _generate_casualties(self) -> np.ndarray:
        """Generate initial casualty distribution"""
        casualties = np.zeros((*self.map_size, 1), dtype=np.float32)
        
        # Create hotspots
        num_hotspots = np.random.randint(3, 8)
        for _ in range(num_hotspots):
            center_x = np.random.randint(0, self.map_size[0])
            center_y = np.random.randint(0, self.map_size[1])
            intensity = np.random.uniform(5, 30)
            radius = np.random.randint(5, 15)
            
            # Create Gaussian distribution around hotspot
            for i in range(max(0, center_x - radius), min(self.map_size[0], center_x + radius)):
                for j in range(max(0, center_y - radius), min(self.map_size[1], center_y + radius)):
                    distance = np.sqrt((i - center_x)**2 + (j - center_y)**2)
                    if distance <= radius:
                        casualties[i, j, 0] += intensity * np.exp(-distance**2 / (2 * (radius/2)**2))
        
        # Clip to max casualties
        casualties = np.clip(casualties, 0, self.max_casualties / 10)
        
        return casualties
    
    def _initialize_resource_locations(self) -> np.ndarray:
        """Initialize resource starting positions"""
        locations = np.zeros((self.total_resources, 2), dtype=np.float32)
        
        # Place resources at strategic locations (edges of map)
        for i in range(self.total_resources):
            if i % 4 == 0:  # Top edge
                locations[i] = [np.random.randint(0, self.map_size[0]), 0]
            elif i % 4 == 1:  # Bottom edge
                locations[i] = [np.random.randint(0, self.map_size[0]), self.map_size[1] - 1]
            elif i % 4 == 2:  # Left edge
                locations[i] = [0, np.random.randint(0, self.map_size[1])]
            else:  # Right edge
                locations[i] = [self.map_size[0] - 1, np.random.randint(0, self.map_size[1])]
        
        return locations
    
    def _move_resource(self, resource_id: int, target: np.ndarray):
        """Move resource towards target location"""
        current = self.resource_locations[resource_id]
        
        # Simple movement: move one step towards target
        dx = np.sign(target[0] - current[0])
        dy = np.sign(target[1] - current[1])
        
        new_x = np.clip(current[0] + dx, 0, self.map_size[0] - 1)
        new_y = np.clip(current[1] + dy, 0, self.map_size[1] - 1)
        
        self.resource_locations[resource_id] = [new_x, new_y]
    
    def _execute_rescue(self, resource_id: int, location: np.ndarray, priority: int) -> Tuple[int, float]:
        """Execute rescue operation at location"""
        x, y = int(location[0]), int(location[1])
        
        # Check if resource is at target location
        resource_loc = self.resource_locations[resource_id].astype(int)
        if not np.array_equal(resource_loc, [x, y]):
            return 0, 0.0  # Not at target yet
        
        # Get casualties at location
        casualties_at_location = self.casualty_map[x, y, 0]
        
        if casualties_at_location <= 0:
            return 0, 0.0
        
        # Calculate rescue effectiveness based on resource type and capacity
        if resource_id < self.num_ambulances:
            rescue_capacity = self.config['environment']['resource_capacity']['ambulance']
        elif resource_id < self.num_ambulances + self.num_fire_trucks:
            rescue_capacity = self.config['environment']['resource_capacity']['fire_truck']
        else:
            rescue_capacity = self.config['environment']['resource_capacity']['rescue_team']
        
        # Priority multiplier
        priority_multiplier = 1.0 + (priority * 0.2)
        
        # Calculate rescued
        rescued = min(casualties_at_location, rescue_capacity * priority_multiplier)
        rescued = int(rescued)
        
        # Update casualty map
        self.casualty_map[x, y, 0] = max(0, casualties_at_location - rescued)
        
        # Update resource capacity
        capacity_used = rescued / rescue_capacity
        self.resource_capacity[resource_id] = max(0, self.resource_capacity[resource_id] - capacity_used * 10)
        
        # Calculate efficiency
        efficiency = rescued / (rescue_capacity * priority_multiplier)
        
        return rescued, efficiency
    
    def _update_disaster_spread(self):
        """Update disaster spread (to be implemented by subclasses)"""
        pass
    
    def _update_casualties(self) -> int:
        """Update casualties based on disaster intensity"""
        # Casualties increase in high-intensity disaster areas
        disaster_threshold = 0.5
        high_intensity_areas = self.disaster_intensity_map > disaster_threshold
        
        # Calculate new casualties
        new_casualties = high_intensity_areas * self.disaster_intensity_map * 0.1
        casualties_lost = int(np.sum(new_casualties))
        
        # Update casualty map
        self.casualty_map = np.clip(
            self.casualty_map + new_casualties,
            0,
            self.max_casualties / 10
        )
        
        return casualties_lost
    
    def _check_termination(self) -> bool:
        """Check if episode should terminate"""
        # Terminate if all casualties are rescued or lost
        total_casualties = np.sum(self.casualty_map)
        disaster_contained = np.max(self.disaster_intensity_map) < 0.1
        
        return total_casualties == 0 or disaster_contained
    
    def _get_observation(self) -> Dict:
        """Get current observation"""
        return {
            'disaster_map': self.disaster_intensity_map.astype(np.float32),
            'casualty_map': self.casualty_map.astype(np.float32),
            'resource_positions': self.resource_locations.astype(np.float32),
            'resource_availability': self.resource_availability,
            'time_remaining': np.array([self.time_limit - self.current_step], dtype=np.float32),
            'resource_capacity': self.resource_capacity.astype(np.float32)
        }
    
    def _get_info(self) -> Dict:
        """Get additional info"""
        return {
            'step': self.current_step,
            'casualties_saved': self.total_casualties_saved,
            'casualties_lost': self.total_casualties_lost,
            'total_casualties': int(np.sum(self.casualty_map)),
            'disaster_intensity': float(np.mean(self.disaster_intensity_map)),
            'resources_active': int(np.sum(self.resource_availability)),
            'avg_resource_capacity': float(np.mean(self.resource_capacity))
        }
    
    def render(self):
        """Render the environment"""
        if self.render_mode == "human":
            self._render_human()
        elif self.render_mode == "rgb_array":
            return self._render_rgb_array()
    
    def _render_human(self):
        """Render for human viewing"""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Disaster intensity
        axes[0].imshow(self.disaster_intensity_map[:, :, 0], cmap='Reds', vmin=0, vmax=1)
        axes[0].set_title('Disaster Intensity')
        axes[0].axis('off')
        
        # Casualties
        axes[1].imshow(self.casualty_map[:, :, 0], cmap='YlOrRd')
        axes[1].set_title(f'Casualties (Total: {int(np.sum(self.casualty_map))})')
        axes[1].axis('off')
        
        # Resources overlay
        axes[2].imshow(self.disaster_intensity_map[:, :, 0], cmap='Greys', alpha=0.3)
        axes[2].scatter(
            self.resource_locations[:, 1],
            self.resource_locations[:, 0],
            c='blue', s=100, marker='o', edgecolors='white', linewidths=2
        )
        axes[2].set_title(f'Resources (Step: {self.current_step})')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.pause(0.01)
        plt.close()
    
    def _render_rgb_array(self) -> np.ndarray:
        """Render as RGB array"""
        # Create RGB visualization
        rgb = np.zeros((*self.map_size, 3), dtype=np.uint8)
        
        # Red channel: disaster intensity
        rgb[:, :, 0] = (self.disaster_intensity_map[:, :, 0] * 255).astype(np.uint8)
        
        # Green channel: resources
        for loc in self.resource_locations.astype(int):
            x, y = loc[0], loc[1]
            if 0 <= x < self.map_size[0] and 0 <= y < self.map_size[1]:
                rgb[x, y, 1] = 255
        
        # Blue channel: casualties
        rgb[:, :, 2] = np.clip(self.casualty_map[:, :, 0] * 10, 0, 255).astype(np.uint8)
        
        return rgb
    
    def close(self):
        """Cleanup"""
        pass
