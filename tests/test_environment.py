"""
Unit Tests for Disaster Environments
"""

import pytest
import numpy as np
import yaml
from src.environment import (
    EarthquakeEnvironment,
    FloodEnvironment,
    FireEnvironment,
    PandemicEnvironment
)


@pytest.fixture
def config():
    """Load test configuration"""
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)


class TestEarthquakeEnvironment:
    """Test earthquake disaster environment"""
    
    def test_initialization(self, config):
        """Test environment initialization"""
        env = EarthquakeEnvironment(config)
        assert env is not None
        assert env.disaster_type == "earthquake"
        assert env.map_size == tuple(config['environment']['map_size'])
    
    def test_reset(self, config):
        """Test environment reset"""
        env = EarthquakeEnvironment(config)
        obs, info = env.reset()
        
        # Check observation structure
        assert 'disaster_map' in obs
        assert 'casualty_map' in obs
        assert 'resource_positions' in obs
        assert 'resource_availability' in obs
        assert 'time_remaining' in obs
        
        # Check info structure
        assert 'magnitude' in info
        assert 'epicenter' in info
        assert 'casualties_saved' in info
        assert 'casualties_lost' in info
    
    def test_step(self, config):
        """Test environment step"""
        env = EarthquakeEnvironment(config)
        obs, info = env.reset()
        
        # Sample action
        action = env.action_space.sample()
        
        # Take step
        next_obs, reward, terminated, truncated, next_info = env.step(action)
        
        # Check types
        assert isinstance(next_obs, dict)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(next_info, dict)
        
        # Check step count incremented
        assert next_info['step'] == 1
    
    def test_aftershocks(self, config):
        """Test aftershock generation"""
        env = EarthquakeEnvironment(config)
        obs, info = env.reset()
        
        # Aftershocks should be generated
        assert 'num_aftershocks' in info
        assert info['num_aftershocks'] >= 0
    
    def test_episode_termination(self, config):
        """Test episode termination conditions"""
        env = EarthquakeEnvironment(config)
        obs, info = env.reset()
        
        done = False
        steps = 0
        max_steps = 100
        
        while not done and steps < max_steps:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
        
        # Episode should terminate within reasonable steps
        assert steps <= config['environment']['time_limit']


class TestFloodEnvironment:
    """Test flood disaster environment"""
    
    def test_initialization(self, config):
        """Test flood environment initialization"""
        env = FloodEnvironment(config)
        assert env.disaster_type == "flood"
        assert hasattr(env, 'water_level_map')
        assert hasattr(env, 'terrain_elevation')
    
    def test_water_propagation(self, config):
        """Test water spread simulation"""
        env = FloodEnvironment(config)
        obs, info = env.reset()
        
        initial_water = np.sum(env.water_level_map)
        
        # Run several steps
        for _ in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
        
        # Water should spread or drain
        final_water = np.sum(env.water_level_map)
        assert final_water != initial_water or initial_water == 0


class TestFireEnvironment:
    """Test fire disaster environment"""
    
    def test_initialization(self, config):
        """Test fire environment initialization"""
        env = FireEnvironment(config)
        assert env.disaster_type == "fire"
        assert hasattr(env, 'fire_intensity_map')
        assert hasattr(env, 'fuel_map')
        assert hasattr(env, 'wind_vector')
    
    def test_fire_spread(self, config):
        """Test fire spread with wind"""
        env = FireEnvironment(config)
        obs, info = env.reset()
        
        initial_fire_area = np.sum(env.fire_intensity_map > 0.1)
        
        # Run several steps
        for _ in range(20):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
        
        # Fire should spread (unless extinguished)
        final_fire_area = np.sum(env.fire_intensity_map > 0.1)
        # Fire area changes (spreads or gets extinguished)
        assert final_fire_area != initial_fire_area or initial_fire_area == 0


class TestPandemicEnvironment:
    """Test pandemic disaster environment"""
    
    def test_initialization(self, config):
        """Test pandemic environment initialization"""
        env = PandemicEnvironment(config)
        assert env.disaster_type == "pandemic"
        assert hasattr(env, 'susceptible_map')
        assert hasattr(env, 'infected_map')
        assert hasattr(env, 'recovered_map')
    
    def test_disease_transmission(self, config):
        """Test SIRD model simulation"""
        env = PandemicEnvironment(config)
        obs, info = env.reset()
        
        initial_infected = info['infected']
        
        # Run several steps
        for _ in range(50):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
        
        # Infection should change over time
        final_infected = info['infected']
        assert final_infected != initial_infected or initial_infected == 0


class TestResourceManagement:
    """Test resource allocation and management"""
    
    def test_resource_movement(self, config):
        """Test resource movement"""
        env = EarthquakeEnvironment(config)
        obs, info = env.reset()
        
        initial_pos = env.resource_locations[0].copy()
        
        # Move resource
        action = {
            'resource_id': 0,
            'target_location': np.array([50, 50], dtype=np.float32),
            'priority': 3
        }
        
        for _ in range(10):
            obs, reward, terminated, truncated, info = env.step(action)
        
        final_pos = env.resource_locations[0]
        
        # Resource should have moved
        assert not np.array_equal(initial_pos, final_pos)
    
    def test_rescue_operation(self, config):
        """Test rescue effectiveness"""
        env = EarthquakeEnvironment(config)
        obs, info = env.reset()
        
        initial_casualties = np.sum(env.casualty_map)
        
        if initial_casualties > 0:
            # Find casualty location
            casualty_locs = np.argwhere(env.casualty_map[:, :, 0] > 0)
            target = casualty_locs[0]
            
            # Direct resource to casualty
            action = {
                'resource_id': 0,
                'target_location': target.astype(np.float32),
                'priority': 4
            }
            
            # Run until resource reaches target
            for _ in range(100):
                obs, reward, terminated, truncated, info = env.step(action)
                if np.sum(env.casualty_map) < initial_casualties:
                    break
            
            # Casualties should be reduced
            final_casualties = np.sum(env.casualty_map)
            assert final_casualties < initial_casualties


class TestRewardShaping:
    """Test reward calculation"""
    
    def test_positive_rewards(self, config):
        """Test positive rewards for saving casualties"""
        env = EarthquakeEnvironment(config)
        obs, info = env.reset()
        
        total_reward = 0
        rewards = []
        
        for _ in range(50):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            rewards.append(reward)
            
            if terminated or truncated:
                break
        
        # Should receive some positive rewards
        assert any(r > 0 for r in rewards)
    
    def test_step_penalty(self, config):
        """Test step penalty exists"""
        env = EarthquakeEnvironment(config)
        obs, info = env.reset()
        
        # Idle action
        action = {
            'resource_id': 0,
            'target_location': np.array([0, 0], dtype=np.float32),
            'priority': 0
        }
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Should have step penalty
        assert reward <= 0


def test_environment_compatibility(config):
    """Test all environments are compatible with Gym interface"""
    environments = [
        EarthquakeEnvironment,
        FloodEnvironment,
        FireEnvironment,
        PandemicEnvironment
    ]
    
    for EnvClass in environments:
        env = EnvClass(config)
        
        # Check Gym interface
        assert hasattr(env, 'reset')
        assert hasattr(env, 'step')
        assert hasattr(env, 'render')
        assert hasattr(env, 'close')
        assert hasattr(env, 'observation_space')
        assert hasattr(env, 'action_space')
        
        # Test reset
        obs, info = env.reset()
        assert obs is not None
        assert info is not None
        
        # Test step
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs is not None
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
