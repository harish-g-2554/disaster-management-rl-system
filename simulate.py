"""
Live Simulation Script
Run interactive disaster simulations with visualization
"""

import argparse
import yaml
import logging
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from datetime import datetime

# Import environments
from src.environment import (
    EarthquakeEnvironment,
    FloodEnvironment,
    FireEnvironment,
    PandemicEnvironment
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = 'config.yaml'):
    """Load configuration file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_environment(scenario: str, config: dict):
    """Create disaster environment based on scenario"""
    env_map = {
        'earthquake': EarthquakeEnvironment,
        'flood': FloodEnvironment,
        'fire': FireEnvironment,
        'pandemic': PandemicEnvironment
    }
    
    if scenario not in env_map:
        raise ValueError(f"Unknown scenario: {scenario}")
    
    return env_map[scenario](config, render_mode=None)


class LiveSimulation:
    """Live simulation with visualization"""
    
    def __init__(self, env, use_random_agent=True):
        self.env = env
        self.use_random_agent = use_random_agent
        self.current_step = 0
        self.episode_reward = 0
        self.done = False
        
        # Initialize plot with better spacing
        self.fig, self.axes = plt.subplots(2, 2, figsize=(16, 12))
        self.fig.suptitle(f'Live Simulation: {env.disaster_type.upper()}', fontsize=18, fontweight='bold')
        plt.subplots_adjust(left=0.08, right=0.95, top=0.93, bottom=0.05, hspace=0.3, wspace=0.3)
        
        # Reset environment
        self.obs, self.info = env.reset()
        
    def update_plot(self, frame):
        """Update visualization for each frame"""
        if self.done:
            return
        
        # Take action
        if self.use_random_agent:
            action = self.env.action_space.sample()
        else:
            # Use a simple heuristic: target areas with most casualties
            casualty_map = self.obs['casualty_map'][:, :, 0]
            max_casualty_idx = np.unravel_index(np.argmax(casualty_map), casualty_map.shape)
            action = np.array([0, max_casualty_idx[0], max_casualty_idx[1], 2])
        
        # Step environment
        self.obs, reward, terminated, truncated, self.info = self.env.step(action)
        self.episode_reward += reward
        self.current_step += 1
        self.done = terminated or truncated
        
        # Clear axes
        for ax in self.axes.flat:
            ax.clear()
        
        # Plot 1: Casualty Map
        ax1 = self.axes[0, 0]
        casualty_map = self.obs['casualty_map'][:, :, 0]
        im1 = ax1.imshow(casualty_map, cmap='Reds', interpolation='nearest', aspect='auto')
        ax1.set_title('Casualty Distribution', fontsize=12, fontweight='bold', pad=10)
        ax1.set_xlabel('X Position', fontsize=10)
        ax1.set_ylabel('Y Position', fontsize=10)
        cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        cbar1.set_label('Casualties', fontsize=10)
        
        # Plot 2: Disaster Intensity
        ax2 = self.axes[0, 1]
        disaster_map = self.obs['disaster_map'][:, :, 0]
        im2 = ax2.imshow(disaster_map, cmap='YlOrRd', interpolation='nearest', aspect='auto')
        ax2.set_title('Disaster Intensity', fontsize=12, fontweight='bold', pad=10)
        ax2.set_xlabel('X Position', fontsize=10)
        ax2.set_ylabel('Y Position', fontsize=10)
        cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        cbar2.set_label('Intensity', fontsize=10)
        
        # Plot 3: Resource Positions
        ax3 = self.axes[1, 0]
        resource_positions = self.obs['resource_positions']
        casualty_background = ax3.imshow(casualty_map, cmap='gray', alpha=0.3, interpolation='nearest', aspect='auto')
        
        # Plot active resources
        active_resources = self.obs['resource_availability'].astype(bool)
        if np.any(active_resources):
            active_pos = resource_positions[active_resources]
            ax3.scatter(active_pos[:, 1], active_pos[:, 0], c='lime', s=150, 
                       marker='s', label=f'Active ({np.sum(active_resources)})', 
                       edgecolors='darkgreen', linewidths=2.5)
        
        # Plot inactive resources
        if np.any(~active_resources):
            inactive_pos = resource_positions[~active_resources]
            ax3.scatter(inactive_pos[:, 1], inactive_pos[:, 0], c='red', s=150, 
                       marker='X', label=f'Busy ({np.sum(~active_resources)})', 
                       edgecolors='darkred', linewidths=2.5)
        
        ax3.set_title('Resource Deployment', fontsize=12, fontweight='bold', pad=10)
        ax3.set_xlabel('X Position', fontsize=10)
        ax3.set_ylabel('Y Position', fontsize=10)
        ax3.legend(loc='upper right', fontsize=9)
        ax3.set_xlim(0, self.env.map_size[1])
        ax3.set_ylim(self.env.map_size[0], 0)
        ax3.grid(True, alpha=0.2)
        
        # Plot 4: Metrics
        ax4 = self.axes[1, 1]
        ax4.axis('off')
        ax4.set_title('Live Metrics', fontsize=12, fontweight='bold', pad=10, loc='left')
        
        metrics_text = f"""SIMULATION METRICS
{'='*40}

⏱  Step: {self.current_step}
💰 Reward: {self.episode_reward:.2f}

👥 CASUALTIES
   Saved: {self.info.get('casualties_saved', 0)}
   Lost: {self.info.get('casualties_lost', 0)}
   Total: {self.info.get('total_casualties', 0)}

🔥 DISASTER
   Intensity: {self.info.get('disaster_intensity', 0):.3f}"""
        
        # Add scenario-specific info
        if 'magnitude' in self.info:
            metrics_text += f"\n   Magnitude: {self.info['magnitude']:.1f}"
        if 'avg_water_level' in self.info:
            metrics_text += f"\n   Water Level: {self.info['avg_water_level']:.2f}m"
            if 'flooded_area' in self.info:
                metrics_text += f"\n   Flooded Area: {self.info['flooded_area']*100:.1f}%"
        if 'fire_area' in self.info:
            metrics_text += f"\n   Fire Area: {self.info['fire_area']*100:.1f}%"
        if 'infected' in self.info:
            metrics_text += f"\n   Infected: {self.info['infected']}"
            if 'susceptible' in self.info:
                metrics_text += f"\n   Susceptible: {self.info['susceptible']}"
        
        metrics_text += f"""

🚑 RESOURCES
   Active: {np.sum(self.obs['resource_availability'])}
   Total: {len(self.obs['resource_availability'])}

⏰ Time Left: {self.obs['time_remaining'][0]:.0f} steps"""
        
        ax4.text(0.05, 0.95, metrics_text, transform=ax4.transAxes,
                fontsize=11, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round,pad=1', facecolor='lightblue', 
                         edgecolor='navy', linewidth=2, alpha=0.9))
        
        if self.done:
            logger.info(f"\nSimulation ended at step {self.current_step}")
            logger.info(f"Final reward: {self.episode_reward:.2f}")
            logger.info(f"Casualties saved: {self.info.get('casualties_saved', 0)}")
            logger.info(f"Casualties lost: {self.info.get('casualties_lost', 0)}")
    
    def run(self, interval=100):
        """Run the simulation"""
        logger.info("Starting live simulation...")
        logger.info("Close the window to stop")
        
        anim = FuncAnimation(self.fig, self.update_plot, interval=interval, 
                           repeat=False, cache_frame_data=False)
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Run live disaster simulation')
    
    parser.add_argument(
        '--scenario',
        type=str,
        default='earthquake',
        choices=['earthquake', 'flood', 'fire', 'pandemic'],
        help='Disaster scenario to simulate'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--render',
        action='store_true',
        help='Enable rendering (default: True for this script)'
    )
    
    parser.add_argument(
        '--interval',
        type=int,
        default=100,
        help='Update interval in milliseconds (default: 100)'
    )
    
    parser.add_argument(
        '--agent',
        type=str,
        default='random',
        choices=['random', 'heuristic'],
        help='Agent type (random or simple heuristic)'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create environment
    logger.info("="*80)
    logger.info(f"LIVE SIMULATION - {args.scenario.upper()}")
    logger.info("="*80)
    
    env = create_environment(args.scenario, config)
    
    # Run simulation
    sim = LiveSimulation(env, use_random_agent=(args.agent == 'random'))
    sim.run(interval=args.interval)
    
    logger.info("="*80)
    logger.info("SIMULATION COMPLETED")
    logger.info("="*80)


if __name__ == '__main__':
    main()
