"""
PPO (Proximal Policy Optimization) Agent
State-of-the-art policy gradient method for disaster management
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class CustomPPONetwork(nn.Module):
    """
    Custom neural network with attention mechanism for disaster scenarios
    """
    
    def __init__(
        self,
        observation_space,
        action_space,
        hidden_dims=[256, 256, 128],
        use_attention=True
    ):
        super().__init__()
        
        self.use_attention = use_attention
        
        # Extract disaster map dimensions
        disaster_map_shape = observation_space['disaster_map'].shape
        
        # CNN for spatial feature extraction
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=8, stride=4, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )
        
        # Calculate CNN output size
        with torch.no_grad():
            sample_input = torch.zeros(1, 1, *disaster_map_shape[:2])
            cnn_output_size = self.cnn(sample_input).shape[1]
        
        # Feature fusion layer
        total_input_size = cnn_output_size * 2  # disaster + casualty maps
        
        # Add resource features
        if 'resource_positions' in observation_space.spaces:
            resource_features = observation_space['resource_positions'].shape[0] * 2
            resource_features += observation_space['resource_availability'].shape[0]
            resource_features += observation_space['time_remaining'].shape[0]
            resource_features += observation_space['resource_capacity'].shape[0]
            total_input_size += resource_features
        
        # Attention mechanism
        if self.use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=total_input_size,
                num_heads=4,
                dropout=0.1
            )
        
        # Policy network
        policy_layers = []
        input_dim = total_input_size
        for hidden_dim in hidden_dims:
            policy_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            input_dim = hidden_dim
        
        self.policy_net = nn.Sequential(*policy_layers)
        
        # Value network
        value_layers = []
        input_dim = total_input_size
        for hidden_dim in hidden_dims[:-1]:
            value_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            input_dim = hidden_dim
        
        self.value_net = nn.Sequential(*value_layers)
        
        logger.info(f"Initialized PPO network with {sum(p.numel() for p in self.parameters())} parameters")
    
    def forward(self, observations: Dict[str, torch.Tensor]):
        """Forward pass"""
        # Extract spatial features
        disaster_features = self.cnn(observations['disaster_map'])
        casualty_features = self.cnn(observations['casualty_map'])
        
        # Flatten resource features
        resource_pos = observations['resource_positions'].flatten(start_dim=1)
        resource_avail = observations['resource_availability'].float()
        time_remaining = observations['time_remaining']
        resource_capacity = observations['resource_capacity']
        
        # Concatenate all features
        features = torch.cat([
            disaster_features,
            casualty_features,
            resource_pos,
            resource_avail,
            time_remaining,
            resource_capacity
        ], dim=1)
        
        # Apply attention
        if self.use_attention:
            features = features.unsqueeze(0)  # Add sequence dimension
            attended_features, _ = self.attention(features, features, features)
            features = attended_features.squeeze(0)
        
        # Policy and value outputs
        policy_logits = self.policy_net(features)
        value = self.value_net(features)
        
        return policy_logits, value


class ProgressCallback(BaseCallback):
    """Callback for logging training progress"""
    
    def __init__(self, check_freq: int = 1000, verbose: int = 1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.best_mean_reward = -np.inf
    
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            # Get episode rewards
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean([ep_info["r"] for ep_info in self.model.ep_info_buffer])
                mean_length = np.mean([ep_info["l"] for ep_info in self.model.ep_info_buffer])
                
                if self.verbose > 0:
                    logger.info(f"Steps: {self.num_timesteps}, Mean Reward: {mean_reward:.2f}, Mean Length: {mean_length:.1f}")
                
                # Save best model
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    if self.verbose > 0:
                        logger.info(f"New best mean reward: {self.best_mean_reward:.2f}")
        
        return True


class PPOAgent:
    """PPO Agent wrapper for disaster management"""
    
    def __init__(
        self,
        env,
        config: Dict[str, Any],
        tensorboard_log: Optional[str] = None
    ):
        self.env = env
        self.config = config
        self.tensorboard_log = tensorboard_log
        
        # Training hyperparameters
        training_config = config['training']
        
        self.model = PPO(
            policy="MultiInputPolicy",
            env=env,
            learning_rate=training_config['learning_rate'],
            n_steps=training_config['n_steps'],
            batch_size=training_config['batch_size'],
            n_epochs=training_config['n_epochs'],
            gamma=training_config['gamma'],
            gae_lambda=training_config['gae_lambda'],
            clip_range=training_config['clip_range'],
            ent_coef=training_config['ent_coef'],
            vf_coef=training_config['vf_coef'],
            max_grad_norm=training_config['max_grad_norm'],
            tensorboard_log=tensorboard_log,
            verbose=1,
            device='cuda' if training_config['use_cuda'] and torch.cuda.is_available() else 'cpu'
        )
        
        logger.info(f"Initialized PPO agent with device: {self.model.device}")
    
    def train(
        self,
        total_timesteps: int,
        callback=None,
        save_path: Optional[str] = None
    ):
        """Train the PPO agent"""
        logger.info(f"Starting PPO training for {total_timesteps} timesteps")
        
        # Setup callbacks
        callbacks = []
        
        if callback is not None:
            callbacks.append(callback)
        
        # Progress callback
        progress_callback = ProgressCallback(check_freq=1000)
        callbacks.append(progress_callback)
        
        # Checkpoint callback
        if save_path:
            checkpoint_callback = CheckpointCallback(
                save_freq=10000,
                save_path=save_path,
                name_prefix="ppo_checkpoint"
            )
            callbacks.append(checkpoint_callback)
        
        # Train
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks
        )
        
        logger.info("PPO training completed")
    
    def predict(self, observation, deterministic: bool = True):
        """Predict action"""
        action, _states = self.model.predict(observation, deterministic=deterministic)
        return action
    
    def save(self, path: str):
        """Save model"""
        self.model.save(path)
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load model"""
        self.model = PPO.load(path, env=self.env)
        logger.info(f"Model loaded from {path}")
    
    def evaluate(self, n_episodes: int = 10, deterministic: bool = True):
        """Evaluate agent performance"""
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(n_episodes):
            obs, info = self.env.reset()
            done = False
            episode_reward = 0
            episode_length = 0
            
            while not done:
                action = self.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                episode_reward += reward
                episode_length += 1
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            logger.info(f"Episode {episode+1}/{n_episodes}: Reward={episode_reward:.2f}, Length={episode_length}")
        
        results = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths),
            'min_reward': np.min(episode_rewards),
            'max_reward': np.max(episode_rewards)
        }
        
        logger.info(f"Evaluation results: {results}")
        return results


def make_ppo_agent(env, config: Dict[str, Any], tensorboard_log: Optional[str] = None):
    """Factory function to create PPO agent"""
    return PPOAgent(env, config, tensorboard_log)
