"""
Main Training Script
Train RL agents on disaster scenarios
"""

import argparse
import yaml
import logging
import os
from pathlib import Path
import torch
import numpy as np
from datetime import datetime

# Import environments
from src.environment import (
    EarthquakeEnvironment,
    FloodEnvironment,
    FireEnvironment,
    PandemicEnvironment
)

# Import agents
from src.agents.ppo_agent import make_ppo_agent

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = 'config.yaml'):
    """Load configuration file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_environment(scenario: str, config: dict, render_mode: str = None):
    """Create disaster environment based on scenario"""
    env_map = {
        'earthquake': EarthquakeEnvironment,
        'flood': FloodEnvironment,
        'fire': FireEnvironment,
        'pandemic': PandemicEnvironment
    }
    
    if scenario not in env_map:
        raise ValueError(f"Unknown scenario: {scenario}. Choose from {list(env_map.keys())}")
    
    env = env_map[scenario](config, render_mode=render_mode)
    logger.info(f"Created {scenario} environment")
    return env


def create_agent(algorithm: str, env, config: dict, tensorboard_log: str = None):
    """Create RL agent based on algorithm"""
    if algorithm.lower() == 'ppo':
        agent = make_ppo_agent(env, config, tensorboard_log)
    elif algorithm.lower() == 'dqn':
        # DQN implementation would go here
        raise NotImplementedError("DQN agent coming in full version")
    elif algorithm.lower() == 'a3c':
        # A3C implementation would go here
        raise NotImplementedError("A3C agent coming in full version")
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    logger.info(f"Created {algorithm.upper()} agent")
    return agent


def train(args):
    """Main training function"""
    logger.info("="*80)
    logger.info("DISASTER RESOURCE ALLOCATION - RL TRAINING")
    logger.info("="*80)
    
    # Load configuration
    config = load_config(args.config)
    
    # Set random seeds
    seed = config.get('random_seed', 42)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    logger.info(f"Random seed set to {seed}")
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Create environment
    env = create_environment(args.scenario, config, render_mode=None)
    
    # Create agent
    tensorboard_log = f"logs/tensorboard/{args.algorithm}_{args.scenario}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    agent = create_agent(args.algorithm, env, config, tensorboard_log)
    
    # Training parameters
    total_timesteps = args.episodes or config['training']['total_timesteps']
    
    logger.info(f"Starting training: {args.algorithm.upper()} on {args.scenario}")
    logger.info(f"Total timesteps: {total_timesteps}")
    logger.info(f"TensorBoard logging: {tensorboard_log}")
    
    # Train
    save_path = f"models/{args.algorithm}_{args.scenario}"
    agent.train(
        total_timesteps=total_timesteps,
        save_path=save_path
    )
    
    # Save final model
    final_model_path = f"models/{args.algorithm}_{args.scenario}_final.zip"
    agent.save(final_model_path)
    
    logger.info("="*80)
    logger.info("TRAINING COMPLETED")
    logger.info(f"Model saved to: {final_model_path}")
    logger.info("="*80)
    
    # Evaluate
    if args.evaluate:
        logger.info("Running final evaluation...")
        results = agent.evaluate(n_episodes=10, deterministic=True)
        
        logger.info("\n" + "="*80)
        logger.info("EVALUATION RESULTS")
        logger.info("="*80)
        for key, value in results.items():
            logger.info(f"{key}: {value:.2f}")
        logger.info("="*80)


def main():
    parser = argparse.ArgumentParser(description='Train RL agents for disaster management')
    
    parser.add_argument(
        '--algorithm',
        type=str,
        default='ppo',
        choices=['ppo', 'dqn', 'a3c'],
        help='RL algorithm to use'
    )
    
    parser.add_argument(
        '--scenario',
        type=str,
        default='earthquake',
        choices=['earthquake', 'flood', 'fire', 'pandemic'],
        help='Disaster scenario'
    )
    
    parser.add_argument(
        '--episodes',
        type=int,
        default=None,
        help='Number of training episodes (overrides config)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--evaluate',
        action='store_true',
        help='Evaluate agent after training'
    )
    
    parser.add_argument(
        '--workers',
        type=int,
        default=4,
        help='Number of parallel workers for training'
    )
    
    args = parser.parse_args()
    
    try:
        train(args)
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
