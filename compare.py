"""
Model Comparison Script
Compare multiple RL agents across different scenarios
"""

import argparse
import yaml
import logging
import os
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns

# Import environments
from src.environment import (
    EarthquakeEnvironment,
    FloodEnvironment,
    FireEnvironment,
    PandemicEnvironment
)

# Import agents
from stable_baselines3 import PPO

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


def evaluate_model(model_path: str, scenario: str, config: dict, n_episodes: int = 10):
    """Evaluate a trained model on a scenario"""
    try:
        # Create environment
        env = create_environment(scenario, config)
        
        # Load model
        model = PPO.load(model_path, env=env)
        
        # Evaluate
        episode_rewards = []
        episode_lengths = []
        casualties_saved_list = []
        casualties_lost_list = []
        
        for episode in range(n_episodes):
            obs, info = env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                episode_length += 1
                done = terminated or truncated
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            casualties_saved_list.append(info.get('casualties_saved', 0))
            casualties_lost_list.append(info.get('casualties_lost', 0))
        
        results = {
            'mean_reward': float(np.mean(episode_rewards)),
            'std_reward': float(np.std(episode_rewards)),
            'mean_length': float(np.mean(episode_lengths)),
            'mean_casualties_saved': float(np.mean(casualties_saved_list)),
            'mean_casualties_lost': float(np.mean(casualties_lost_list)),
            'success_rate': float(np.sum(np.array(episode_rewards) > 0) / n_episodes)
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error evaluating {model_path} on {scenario}: {e}")
        return None


def compare_models(model_paths: List[str], scenarios: List[str], config: dict, n_episodes: int = 10):
    """Compare multiple models across scenarios"""
    results = {}
    
    for model_path in model_paths:
        model_name = Path(model_path).stem
        results[model_name] = {}
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Evaluating: {model_name}")
        logger.info(f"{'='*80}")
        
        for scenario in scenarios:
            logger.info(f"\nScenario: {scenario}")
            
            eval_results = evaluate_model(model_path, scenario, config, n_episodes)
            
            if eval_results:
                results[model_name][scenario] = eval_results
                logger.info(f"  Mean Reward: {eval_results['mean_reward']:.2f} ± {eval_results['std_reward']:.2f}")
                logger.info(f"  Mean Length: {eval_results['mean_length']:.2f}")
                logger.info(f"  Casualties Saved: {eval_results['mean_casualties_saved']:.2f}")
                logger.info(f"  Success Rate: {eval_results['success_rate']:.2%}")
            else:
                results[model_name][scenario] = None
    
    return results


def generate_comparison_report(results: Dict, output_path: str = 'results/comparison_report.json'):
    """Generate and save comparison report"""
    os.makedirs('results', exist_ok=True)
    
    # Save JSON
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nComparison report saved to: {output_path}")
    
    # Generate visualizations
    try:
        generate_comparison_plots(results)
    except Exception as e:
        logger.warning(f"Could not generate plots: {e}")


def generate_comparison_plots(results: Dict):
    """Generate comparison visualizations"""
    os.makedirs('results/plots', exist_ok=True)
    
    # Extract data for plotting
    models = list(results.keys())
    scenarios = []
    for model_results in results.values():
        scenarios.extend(model_results.keys())
    scenarios = list(set(scenarios))
    
    # Plot 1: Mean Rewards Comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(scenarios))
    width = 0.8 / len(models)
    
    for i, model in enumerate(models):
        rewards = []
        for scenario in scenarios:
            if scenario in results[model] and results[model][scenario]:
                rewards.append(results[model][scenario]['mean_reward'])
            else:
                rewards.append(0)
        
        ax.bar(x + i * width, rewards, width, label=model)
    
    ax.set_xlabel('Scenario')
    ax.set_ylabel('Mean Reward')
    ax.set_title('Model Performance Comparison - Mean Reward')
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(scenarios)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/plots/reward_comparison.png', dpi=150)
    plt.close()
    
    # Plot 2: Casualties Saved Comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, model in enumerate(models):
        casualties = []
        for scenario in scenarios:
            if scenario in results[model] and results[model][scenario]:
                casualties.append(results[model][scenario]['mean_casualties_saved'])
            else:
                casualties.append(0)
        
        ax.bar(x + i * width, casualties, width, label=model)
    
    ax.set_xlabel('Scenario')
    ax.set_ylabel('Casualties Saved')
    ax.set_title('Model Performance Comparison - Casualties Saved')
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(scenarios)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/plots/casualties_comparison.png', dpi=150)
    plt.close()
    
    # Plot 3: Success Rate Heatmap
    fig, ax = plt.subplots(figsize=(10, 6))
    
    success_matrix = []
    for model in models:
        row = []
        for scenario in scenarios:
            if scenario in results[model] and results[model][scenario]:
                row.append(results[model][scenario]['success_rate'])
            else:
                row.append(0)
        success_matrix.append(row)
    
    sns.heatmap(success_matrix, annot=True, fmt='.2%', cmap='YlGnBu',
                xticklabels=scenarios, yticklabels=models, ax=ax)
    ax.set_title('Model Success Rate by Scenario')
    
    plt.tight_layout()
    plt.savefig('results/plots/success_rate_heatmap.png', dpi=150)
    plt.close()
    
    logger.info("Comparison plots saved to: results/plots/")


def print_summary(results: Dict):
    """Print comparison summary"""
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80 + "\n")
    
    for model_name, model_results in results.items():
        print(f"\n{model_name.upper()}")
        print("-" * 80)
        
        for scenario, scenario_results in model_results.items():
            if scenario_results:
                print(f"\n  {scenario.capitalize()}:")
                print(f"    Mean Reward: {scenario_results['mean_reward']:>12.2f} ± {scenario_results['std_reward']:.2f}")
                print(f"    Mean Length: {scenario_results['mean_length']:>12.2f}")
                print(f"    Casualties Saved: {scenario_results['mean_casualties_saved']:>8.0f}")
                print(f"    Casualties Lost: {scenario_results['mean_casualties_lost']:>9.0f}")
                print(f"    Success Rate: {scenario_results['success_rate']:>11.2%}")
            else:
                print(f"\n  {scenario.capitalize()}: Evaluation failed")
    
    print("\n" + "="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Compare RL agents across scenarios')
    
    parser.add_argument(
        '--models',
        type=str,
        nargs='+',
        default=None,
        help='Model files to compare (if not specified, will use all models in models/ directory)'
    )
    
    parser.add_argument(
        '--algorithms',
        type=str,
        nargs='+',
        default=['ppo'],
        help='Algorithms to compare (ppo, dqn, a3c)'
    )
    
    parser.add_argument(
        '--scenarios',
        type=str,
        nargs='+',
        default=['earthquake', 'flood', 'fire', 'pandemic'],
        help='Scenarios to test on'
    )
    
    parser.add_argument(
        '--episodes',
        type=int,
        default=10,
        help='Number of episodes per evaluation'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Get model paths
    if args.models:
        model_paths = args.models
    else:
        # Find all models in models/ directory
        model_paths = []
        if os.path.exists('models'):
            for filename in os.listdir('models'):
                if filename.endswith('.zip'):
                    # Check if model matches requested algorithms
                    for algo in args.algorithms:
                        if algo in filename.lower():
                            model_paths.append(os.path.join('models', filename))
                            break
    
    if not model_paths:
        logger.error("No models found to compare!")
        logger.info("Train some models first using: python train.py")
        return
    
    # Filter scenarios to only enabled ones
    enabled_scenarios = []
    for scenario in args.scenarios:
        if scenario in config['scenarios'] and config['scenarios'][scenario]['enabled']:
            enabled_scenarios.append(scenario)
        else:
            logger.warning(f"Scenario '{scenario}' is not enabled in config, skipping")
    
    if not enabled_scenarios:
        logger.error("No enabled scenarios to test!")
        return
    
    logger.info("\n" + "="*80)
    logger.info("MODEL COMPARISON")
    logger.info("="*80)
    logger.info(f"Models: {len(model_paths)}")
    logger.info(f"Scenarios: {', '.join(enabled_scenarios)}")
    logger.info(f"Episodes per evaluation: {args.episodes}")
    logger.info("="*80 + "\n")
    
    # Compare models
    results = compare_models(model_paths, enabled_scenarios, config, args.episodes)
    
    # Print summary
    print_summary(results)
    
    # Generate report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"results/comparison_{timestamp}.json"
    generate_comparison_report(results, report_path)
    
    logger.info("\n" + "="*80)
    logger.info("COMPARISON COMPLETED")
    logger.info("="*80)


if __name__ == '__main__':
    main()
