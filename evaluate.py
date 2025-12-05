"""
Agent Evaluation Script
Evaluate trained agents on disaster scenarios
"""

import argparse
import yaml
import logging
import numpy as np
import json
import os
from datetime import datetime
from pathlib import Path

from src.environment import (
    EarthquakeEnvironment,
    FloodEnvironment,
    FireEnvironment,
    PandemicEnvironment
)

from stable_baselines3 import PPO

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path='config.yaml'):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_environment(scenario, config):
    env_map = {
        'earthquake': EarthquakeEnvironment,
        'flood': FloodEnvironment,
        'fire': FireEnvironment,
        'pandemic': PandemicEnvironment
    }
    return env_map[scenario](config, render_mode=None)


def evaluate_agent(model_path, scenario, config, num_episodes=100, render=False):
    """Evaluate agent performance"""
    
    logger.info(f"Loading model from {model_path}")
    logger.info(f"Evaluating on {scenario} scenario")
    
    # Create environment
    env = create_environment(scenario, config)
    
    # Load model
    model = PPO.load(model_path, env=env)
    
    # Evaluation metrics
    episode_rewards = []
    episode_lengths = []
    casualties_saved_list = []
    casualties_lost_list = []
    response_times = []
    resource_utilization = []
    
    logger.info(f"Running {num_episodes} evaluation episodes...")
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            episode_length += 1
            
            if render and episode == 0:  # Render first episode
                env.render()
        
        # Collect metrics
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        casualties_saved_list.append(info.get('casualties_saved', 0))
        casualties_lost_list.append(info.get('casualties_lost', 0))
        
        # Calculate response time (avg steps to reach casualties)
        response_time = episode_length / max(1, info.get('casualties_saved', 1))
        response_times.append(response_time)
        
        # Resource utilization
        util = info.get('resources_active', 0) / env.total_resources
        resource_utilization.append(util)
        
        if (episode + 1) % 10 == 0:
            logger.info(f"Episode {episode+1}/{num_episodes} - Reward: {episode_reward:.2f}")
    
    # Calculate statistics
    results = {
        'model_path': model_path,
        'scenario': scenario,
        'num_episodes': num_episodes,
        'timestamp': datetime.now().isoformat(),
        'metrics': {
            'mean_reward': float(np.mean(episode_rewards)),
            'std_reward': float(np.std(episode_rewards)),
            'min_reward': float(np.min(episode_rewards)),
            'max_reward': float(np.max(episode_rewards)),
            'mean_length': float(np.mean(episode_lengths)),
            'mean_casualties_saved': float(np.mean(casualties_saved_list)),
            'mean_casualties_lost': float(np.mean(casualties_lost_list)),
            'mean_response_time': float(np.mean(response_times)),
            'mean_resource_utilization': float(np.mean(resource_utilization)),
            'save_rate': float(np.mean([s / max(1, s+l) for s, l in zip(casualties_saved_list, casualties_lost_list)]))
        }
    }
    
    # Print results
    logger.info("\n" + "="*70)
    logger.info("EVALUATION RESULTS")
    logger.info("="*70)
    for key, value in results['metrics'].items():
        logger.info(f"{key:.<40} {value:.4f}")
    logger.info("="*70 + "\n")
    
    return results


def compare_with_baselines(scenario, config, num_episodes=50):
    """Compare agent with baseline algorithms"""
    
    env = create_environment(scenario, config)
    
    baselines = {
        'Random': lambda obs: env.action_space.sample(),
        'Greedy': greedy_policy,
        'Nearest': nearest_policy
    }
    
    results = {}
    
    for name, policy in baselines.items():
        logger.info(f"Evaluating {name} baseline...")
        
        episode_rewards = []
        casualties_saved = []
        
        for episode in range(num_episodes):
            obs, info = env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                action = policy(obs) if callable(policy) else policy
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                episode_reward += reward
            
            episode_rewards.append(episode_reward)
            casualties_saved.append(info.get('casualties_saved', 0))
        
        results[name] = {
            'mean_reward': float(np.mean(episode_rewards)),
            'std_reward': float(np.std(episode_rewards)),
            'mean_casualties_saved': float(np.mean(casualties_saved))
        }
    
    return results


def greedy_policy(obs):
    """Greedy baseline: always go to highest casualty area"""
    casualty_map = obs['casualty_map'][:, :, 0]
    resource_positions = obs['resource_positions']
    
    # Find highest casualty location
    max_idx = np.argmax(casualty_map)
    target_x, target_y = np.unravel_index(max_idx, casualty_map.shape)
    
    # Select closest available resource
    resource_id = 0
    if obs['resource_availability'][0] == 0 and len(resource_positions) > 1:
        resource_id = 1
    
    return {
        'resource_id': resource_id,
        'target_location': np.array([target_x, target_y], dtype=np.float32),
        'priority': 4  # Max priority
    }


def nearest_policy(obs):
    """Nearest neighbor baseline"""
    casualty_map = obs['casualty_map'][:, :, 0]
    resource_positions = obs['resource_positions']
    
    # Find all casualty locations
    casualty_locs = np.argwhere(casualty_map > 0)
    
    if len(casualty_locs) == 0:
        return {
            'resource_id': 0,
            'target_location': np.array([0, 0], dtype=np.float32),
            'priority': 0
        }
    
    # For first resource, find nearest casualty
    resource_pos = resource_positions[0]
    distances = np.linalg.norm(casualty_locs - resource_pos, axis=1)
    nearest_idx = np.argmin(distances)
    target = casualty_locs[nearest_idx]
    
    return {
        'resource_id': 0,
        'target_location': target.astype(np.float32),
        'priority': 3
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate RL agent')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--scenario', type=str, default='earthquake', 
                       choices=['earthquake', 'flood', 'fire', 'pandemic'])
    parser.add_argument('--episodes', type=int, default=100, help='Number of episodes')
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--render', action='store_true', help='Render evaluation')
    parser.add_argument('--save', action='store_true', help='Save results to file')
    parser.add_argument('--compare-baselines', action='store_true', help='Compare with baselines')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Evaluate agent
    results = evaluate_agent(
        args.model,
        args.scenario,
        config,
        num_episodes=args.episodes,
        render=args.render
    )
    
    # Compare with baselines
    if args.compare_baselines:
        logger.info("\nComparing with baseline algorithms...")
        baseline_results = compare_with_baselines(args.scenario, config, num_episodes=50)
        results['baselines'] = baseline_results
        
        logger.info("\nBaseline Comparison:")
        logger.info("="*70)
        for name, metrics in baseline_results.items():
            logger.info(f"{name}:")
            for key, value in metrics.items():
                logger.info(f"  {key}: {value:.4f}")
        logger.info("="*70)
    
    # Save results
    if args.save:
        os.makedirs('results', exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_file = f"results/evaluation_{args.scenario}_{timestamp}.json"
        
        with open(result_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"\n✅ Results saved to {result_file}")


if __name__ == '__main__':
    main()
