"""
Generate Comprehensive Training Report
Creates HTML report with model performance metrics, visualizations, and analysis
"""

import os
import json
import yaml
from pathlib import Path
from datetime import datetime
import numpy as np
from stable_baselines3 import PPO
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
import sys
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.environment.earthquake_env import EarthquakeEnvironment
from src.environment.flood_fire_env import FloodEnvironment, FireEnvironment
from src.environment.pandemic_env import PandemicEnvironment


class ReportGenerator:
    """Generate comprehensive HTML report for trained models"""
    
    def __init__(self, config_path='config.yaml'):
        """Initialize report generator"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.models_dir = Path('models')
        self.results_dir = Path('results')
        self.results_dir.mkdir(exist_ok=True)
        
        self.scenarios = {
            'earthquake': EarthquakeEnvironment,
            'flood': FloodEnvironment,
            'fire': FireEnvironment,
            'pandemic': PandemicEnvironment
        }
        
        self.report_data = {
            'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'models': {},
            'comparisons': {}
        }
    
    def evaluate_model(self, scenario_name, n_episodes=10):
        """Evaluate a trained model"""
        print(f"📊 Evaluating {scenario_name} model...")
        
        model_path = self.models_dir / f'ppo_{scenario_name}_final.zip'
        if not model_path.exists():
            print(f"⚠️  Model not found: {model_path}")
            return None
        
        try:
            # Load model
            model = PPO.load(str(model_path))
            
            # Create environment
            env_class = self.scenarios[scenario_name]
            env = env_class(self.config)
            
            # Evaluate
            episode_rewards = []
            episode_lengths = []
            metrics_history = {
                'casualties_saved': [],
                'casualties_lost': [],
                'disaster_intensity': [],
                'resources_used': []
            }
            
            for episode in range(n_episodes):
                obs, info = env.reset()
                done = False
                truncated = False
                episode_reward = 0
                episode_length = 0
                
                while not (done or truncated):
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, done, truncated, info = env.step(action)
                    episode_reward += reward
                    episode_length += 1
                
                episode_rewards.append(episode_reward)
                episode_lengths.append(episode_length)
                
                # Collect metrics
                metrics_history['casualties_saved'].append(info.get('casualties_saved', 0))
                metrics_history['casualties_lost'].append(info.get('casualties_lost', 0))
                metrics_history['disaster_intensity'].append(info.get('disaster_intensity', 0))
                metrics_history['resources_used'].append(
                    len(env.resource_availability) - np.sum(env.resource_availability)
                )
            
            # Calculate statistics
            results = {
                'mean_reward': float(np.mean(episode_rewards)),
                'std_reward': float(np.std(episode_rewards)),
                'mean_length': float(np.mean(episode_lengths)),
                'mean_casualties_saved': float(np.mean(metrics_history['casualties_saved'])),
                'mean_casualties_lost': float(np.mean(metrics_history['casualties_lost'])),
                'mean_disaster_intensity': float(np.mean(metrics_history['disaster_intensity'])),
                'mean_resources_used': float(np.mean(metrics_history['resources_used'])),
                'episode_rewards': [float(r) for r in episode_rewards],
                'metrics_history': {k: [float(v) for v in vals] 
                                   for k, vals in metrics_history.items()}
            }
            
            env.close()
            return results
            
        except Exception as e:
            print(f"❌ Error evaluating {scenario_name}: {str(e)}")
            return None
    
    def create_visualizations(self):
        """Create visualization plots"""
        print("📈 Creating visualizations...")
        
        plots_dir = self.results_dir / 'plots'
        plots_dir.mkdir(exist_ok=True)
        
        # Performance comparison chart
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        scenarios = list(self.report_data['models'].keys())
        
        # Plot 1: Mean Rewards
        ax = axes[0, 0]
        rewards = [self.report_data['models'][s]['mean_reward'] for s in scenarios]
        colors = plt.cm.viridis(np.linspace(0, 0.8, len(scenarios)))
        bars = ax.bar(scenarios, rewards, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_title('Mean Episode Reward', fontweight='bold')
        ax.set_ylabel('Reward')
        ax.grid(axis='y', alpha=0.3)
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{rewards[i]:.1f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 2: Casualties Saved vs Lost
        ax = axes[0, 1]
        x = np.arange(len(scenarios))
        width = 0.35
        saved = [self.report_data['models'][s]['mean_casualties_saved'] for s in scenarios]
        lost = [self.report_data['models'][s]['mean_casualties_lost'] for s in scenarios]
        ax.bar(x - width/2, saved, width, label='Saved', color='green', alpha=0.7, edgecolor='black')
        ax.bar(x + width/2, lost, width, label='Lost', color='red', alpha=0.7, edgecolor='black')
        ax.set_title('Casualties Management', fontweight='bold')
        ax.set_ylabel('Count')
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # Plot 3: Disaster Intensity
        ax = axes[1, 0]
        intensity = [self.report_data['models'][s]['mean_disaster_intensity'] for s in scenarios]
        bars = ax.bar(scenarios, intensity, color='orange', alpha=0.7, edgecolor='black', linewidth=1.5)
        ax.set_title('Average Disaster Intensity', fontweight='bold')
        ax.set_ylabel('Intensity')
        ax.grid(axis='y', alpha=0.3)
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{intensity[i]:.2f}', ha='center', va='bottom', fontweight='bold')
        
        # Plot 4: Resource Utilization
        ax = axes[1, 1]
        resources = [self.report_data['models'][s]['mean_resources_used'] for s in scenarios]
        bars = ax.bar(scenarios, resources, color='blue', alpha=0.7, edgecolor='black', linewidth=1.5)
        ax.set_title('Average Resources Used', fontweight='bold')
        ax.set_ylabel('Resources')
        ax.grid(axis='y', alpha=0.3)
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{resources[i]:.1f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(plots_dir / 'performance_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Individual episode rewards plots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Episode Rewards Distribution', fontsize=16, fontweight='bold')
        
        for idx, scenario in enumerate(scenarios):
            ax = axes[idx // 2, idx % 2]
            rewards = self.report_data['models'][scenario]['episode_rewards']
            ax.plot(rewards, marker='o', linewidth=2, markersize=6, color=colors[idx])
            ax.axhline(y=np.mean(rewards), color='red', linestyle='--', 
                      linewidth=2, label=f'Mean: {np.mean(rewards):.1f}')
            ax.set_title(f'{scenario.capitalize()}', fontweight='bold')
            ax.set_xlabel('Episode')
            ax.set_ylabel('Reward')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(plots_dir / 'episode_rewards.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Visualizations saved to {plots_dir}")
    
    def generate_html_report(self):
        """Generate HTML report"""
        print("📝 Generating HTML report...")
        
        html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RL Disaster Management - Training Report</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
            overflow: hidden;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }}
        .header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
        }}
        .header p {{
            font-size: 1.1em;
            opacity: 0.9;
        }}
        .content {{
            padding: 40px;
        }}
        .section {{
            margin-bottom: 40px;
        }}
        .section h2 {{
            color: #667eea;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
            margin-bottom: 20px;
            font-size: 1.8em;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .stat-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 25px;
            border-radius: 10px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            transition: transform 0.3s;
        }}
        .stat-card:hover {{
            transform: translateY(-5px);
        }}
        .stat-card h3 {{
            font-size: 1.2em;
            margin-bottom: 10px;
            opacity: 0.9;
        }}
        .stat-card .value {{
            font-size: 2.5em;
            font-weight: bold;
            margin: 10px 0;
        }}
        .stat-card .label {{
            font-size: 0.9em;
            opacity: 0.8;
        }}
        .model-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            border-radius: 8px;
            overflow: hidden;
        }}
        .model-table th {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px;
            text-align: left;
            font-weight: 600;
        }}
        .model-table td {{
            padding: 12px 15px;
            border-bottom: 1px solid #eee;
        }}
        .model-table tr:hover {{
            background-color: #f5f5f5;
        }}
        .model-table tr:last-child td {{
            border-bottom: none;
        }}
        .good {{
            color: #28a745;
            font-weight: bold;
        }}
        .bad {{
            color: #dc3545;
            font-weight: bold;
        }}
        .neutral {{
            color: #ffc107;
            font-weight: bold;
        }}
        .visualization {{
            margin: 30px 0;
            text-align: center;
        }}
        .visualization img {{
            max-width: 100%;
            height: auto;
            border-radius: 10px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        }}
        .footer {{
            background: #f8f9fa;
            padding: 20px;
            text-align: center;
            color: #666;
            border-top: 2px solid #eee;
        }}
        .badge {{
            display: inline-block;
            padding: 5px 15px;
            border-radius: 20px;
            font-size: 0.9em;
            font-weight: bold;
            margin: 0 5px;
        }}
        .badge-success {{
            background: #28a745;
            color: white;
        }}
        .badge-warning {{
            background: #ffc107;
            color: #333;
        }}
        .badge-danger {{
            background: #dc3545;
            color: white;
        }}
        .badge-info {{
            background: #17a2b8;
            color: white;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🚨 RL Disaster Management System</h1>
            <p>Comprehensive Training Report</p>
            <p style="font-size: 0.9em; margin-top: 10px;">Generated: {self.report_data['generated_at']}</p>
        </div>
        
        <div class="content">
            <!-- Summary Section -->
            <div class="section">
                <h2>📊 Executive Summary</h2>
                <div class="stats-grid">
"""
        
        # Add summary stats for each model
        for scenario, data in self.report_data['models'].items():
            html += f"""
                    <div class="stat-card">
                        <h3>🔥 {scenario.upper()}</h3>
                        <div class="value">{data['mean_reward']:.1f}</div>
                        <div class="label">Mean Reward</div>
                        <div style="margin-top: 15px; font-size: 0.9em;">
                            <div>✅ Saved: <strong>{data['mean_casualties_saved']:.0f}</strong></div>
                            <div>❌ Lost: <strong>{data['mean_casualties_lost']:.0f}</strong></div>
                        </div>
                    </div>
"""
        
        html += """
                </div>
            </div>
            
            <!-- Detailed Metrics Table -->
            <div class="section">
                <h2>📈 Detailed Performance Metrics</h2>
                <table class="model-table">
                    <thead>
                        <tr>
                            <th>Scenario</th>
                            <th>Mean Reward</th>
                            <th>Std Reward</th>
                            <th>Episode Length</th>
                            <th>Casualties Saved</th>
                            <th>Casualties Lost</th>
                            <th>Disaster Intensity</th>
                            <th>Resources Used</th>
                        </tr>
                    </thead>
                    <tbody>
"""
        
        for scenario, data in self.report_data['models'].items():
            reward_class = 'good' if data['mean_reward'] > -1000 else 'neutral' if data['mean_reward'] > -2000 else 'bad'
            html += f"""
                        <tr>
                            <td><strong>{scenario.capitalize()}</strong></td>
                            <td class="{reward_class}">{data['mean_reward']:.2f}</td>
                            <td>{data['std_reward']:.2f}</td>
                            <td>{data['mean_length']:.1f}</td>
                            <td class="good">{data['mean_casualties_saved']:.0f}</td>
                            <td class="bad">{data['mean_casualties_lost']:.0f}</td>
                            <td class="neutral">{data['mean_disaster_intensity']:.3f}</td>
                            <td>{data['mean_resources_used']:.1f}</td>
                        </tr>
"""
        
        html += """
                    </tbody>
                </table>
            </div>
            
            <!-- Visualizations -->
            <div class="section">
                <h2>📊 Performance Visualizations</h2>
                <div class="visualization">
                    <h3>Overall Performance Comparison</h3>
                    <img src="plots/performance_comparison.png" alt="Performance Comparison">
                </div>
                <div class="visualization">
                    <h3>Episode Rewards Distribution</h3>
                    <img src="plots/episode_rewards.png" alt="Episode Rewards">
                </div>
            </div>
            
            <!-- Insights Section -->
            <div class="section">
                <h2>💡 Key Insights</h2>
"""
        
        # Generate insights
        best_scenario = max(self.report_data['models'].items(), 
                          key=lambda x: x[1]['mean_reward'])[0]
        worst_scenario = min(self.report_data['models'].items(), 
                           key=lambda x: x[1]['mean_reward'])[0]
        
        total_saved = sum(d['mean_casualties_saved'] for d in self.report_data['models'].values())
        total_lost = sum(d['mean_casualties_lost'] for d in self.report_data['models'].values())
        
        html += f"""
                <ul style="line-height: 2;">
                    <li><span class="badge badge-success">Best Performance</span> 
                        <strong>{best_scenario.capitalize()}</strong> scenario achieved the highest mean reward 
                        ({self.report_data['models'][best_scenario]['mean_reward']:.2f})</li>
                    
                    <li><span class="badge badge-warning">Needs Improvement</span> 
                        <strong>{worst_scenario.capitalize()}</strong> scenario requires additional training 
                        ({self.report_data['models'][worst_scenario]['mean_reward']:.2f})</li>
                    
                    <li><span class="badge badge-info">Overall Impact</span> 
                        Across all scenarios, an average of <strong>{total_saved/len(self.report_data['models']):.0f}</strong> 
                        casualties were saved per episode</li>
                    
                    <li><span class="badge badge-danger">Loss Minimization</span> 
                        Average casualties lost: <strong>{total_lost/len(self.report_data['models']):.0f}</strong> per episode 
                        - Target for optimization</li>
                </ul>
            </div>
            
            <!-- Configuration -->
            <div class="section">
                <h2>⚙️ Training Configuration</h2>
                <table class="model-table">
                    <tr>
                        <td><strong>Environment Size</strong></td>
                        <td>{self.config['environment']['map_size'][0]}x{self.config['environment']['map_size'][1]}</td>
                    </tr>
                    <tr>
                        <td><strong>Max Steps</strong></td>
                        <td>{self.config['environment']['time_limit']}</td>
                    </tr>
                    <tr>
                        <td><strong>Total Resources</strong></td>
                        <td>{sum(self.config['environment']['num_resources'].values())}</td>
                    </tr>
                    <tr>
                        <td><strong>Ambulances</strong></td>
                        <td>{self.config['environment']['num_resources']['ambulances']}</td>
                    </tr>
                    <tr>
                        <td><strong>Fire Trucks</strong></td>
                        <td>{self.config['environment']['num_resources']['fire_trucks']}</td>
                    </tr>
                    <tr>
                        <td><strong>Rescue Teams</strong></td>
                        <td>{self.config['environment']['num_resources']['rescue_teams']}</td>
                    </tr>
                    <tr>
                        <td><strong>Algorithm</strong></td>
                        <td>{self.config['training']['algorithm'].upper()}</td>
                    </tr>
                    <tr>
                        <td><strong>Total Timesteps</strong></td>
                        <td>{self.config['training']['total_timesteps']:,}</td>
                    </tr>
                    <tr>
                        <td><strong>Learning Rate</strong></td>
                        <td>{self.config['training']['learning_rate']}</td>
                    </tr>
                </table>
            </div>
        </div>
        
        <div class="footer">
            <p>🤖 Generated by RL Disaster Management System</p>
            <p>For more information, visit the project repository</p>
        </div>
    </div>
</body>
</html>
"""
        
        report_path = self.results_dir / 'report.html'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html)
        
        print(f"✅ Report saved to {report_path}")
        return report_path
    
    def generate(self):
        """Generate complete report"""
        print("\n" + "="*60)
        print("🚨 DISASTER MANAGEMENT TRAINING REPORT GENERATOR")
        print("="*60 + "\n")
        
        # Evaluate all models
        for scenario in self.scenarios.keys():
            results = self.evaluate_model(scenario)
            if results:
                self.report_data['models'][scenario] = results
        
        if not self.report_data['models']:
            print("❌ No models found to evaluate!")
            return None
        
        # Save JSON report
        json_path = self.results_dir / 'report_data.json'
        with open(json_path, 'w') as f:
            json.dump(self.report_data, f, indent=2)
        print(f"✅ JSON data saved to {json_path}")
        
        # Create visualizations
        self.create_visualizations()
        
        # Generate HTML report
        report_path = self.generate_html_report()
        
        print("\n" + "="*60)
        print("✅ REPORT GENERATION COMPLETE!")
        print("="*60)
        print(f"\n📄 HTML Report: {report_path}")
        print(f"📊 JSON Data: {json_path}")
        print(f"📈 Visualizations: {self.results_dir / 'plots'}")
        print("\nOpen the HTML report in your browser to view the full analysis.\n")
        
        return report_path


def main():
    """Main entry point"""
    generator = ReportGenerator()
    generator.generate()


if __name__ == '__main__':
    main()
