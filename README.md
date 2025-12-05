# 🚨 Intelligent Disaster Resource Allocation System

A comprehensive Reinforcement Learning system for optimizing disaster response and resource allocation across multiple disaster scenarios including earthquakes, floods, fires, and pandemics.

## 🎯 Overview

This project uses **Proximal Policy Optimization (PPO)** to train intelligent agents that can:
- Deploy emergency resources (ambulances, fire trucks, rescue teams)
- Minimize casualties and response time
- Adapt to different disaster scenarios
- Provide real-time decision support

## 🛠️ Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+ (for dashboard)
- Git

### 1. Clone & Setup
```bash
git clone <your-repo-url>
cd disaster-rl-system

# Create virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Models
```bash
# Train all scenarios (takes ~2-4 hours)
python train.py

# Or train specific scenario
python train.py --scenario earthquake
```

### 3. Run Dashboard
```bash
# Install dashboard dependencies
cd dashboard
npm install
npm run build
cd ..

# Launch system
python main.py
# Select option 5: Launch Dashboard
# Open: http://localhost:5000
```

## 📊 Features

### 🤖 AI Algorithms
- **PPO (Primary)**: Proximal Policy Optimization for stable policy learning
- **DQN**: Deep Q-Network (configured, not implemented)
- **A3C**: Actor-Critic (configured, not implemented)

### 🌍 Disaster Scenarios
- **🌋 Earthquake**: Building collapse, aftershocks, magnitude-based damage
- **🌊 Flood**: Water propagation, terrain-based flow, drainage simulation  
- **🔥 Fire**: Wind-driven spread, fuel consumption, extinguishing operations
- **🦠 Pandemic**: Disease spread, quarantine zones, medical resource allocation

### 📈 Monitoring & Visualization
- Real-time simulation dashboard
- TensorBoard integration for training metrics
- Comprehensive performance reports
- Live disaster map visualization

## 🏗️ Architecture

### State Representation (23 variables)
- **Core**: Disaster map, casualty positions, resource locations, availability, time
- **Scenario-specific**: Wind patterns, water levels, infection rates, building density

### Action Space
- **Resource Selection**: Choose from 33 resources (10 ambulances + 8 fire trucks + 15 rescue teams)
- **Target Location**: Deploy to any (x,y) coordinate on 100×100 grid
- **Priority Level**: Set urgency (0-4 scale)

### Reward System
```yaml
casualties_saved: +100.0
casualties_lost: -50.0
resource_efficiency: +10.0
response_time_penalty: -1.0
disaster_contained: +1000.0
step_penalty: -0.1
```

## 📁 Project Structure
```
disaster-rl-system/
├── src/                    # Core RL implementation
│   ├── agents/            # PPO and other RL agents
│   └── environment/       # Disaster scenario environments
├── backend/               # Flask API server
├── dashboard/             # React web interface
├── tests/                 # Unit tests
├── config.yaml           # System configuration
├── train.py              # Training script
├── main.py               # Main application entry
└── requirements.txt      # Python dependencies
```

## 🚀 Usage Examples

### Training Custom Scenarios
```python
# Modify config.yaml for custom parameters
scenarios:
  earthquake:
    magnitude_range: [6.0, 8.5]  # Stronger earthquakes
    building_collapse_rate: 0.6  # More collapses

# Then train
python train.py --scenario earthquake --timesteps 2000000
```

### API Usage
```python
import requests

# Start simulation via API
response = requests.post('http://localhost:5000/api/simulation/start', {
    'scenario': 'flood',
    'model_path': 'models/ppo_flood_final.zip'
})

# Get real-time metrics
metrics = requests.get('http://localhost:5000/api/metrics/realtime')
```

### Live Simulation
```bash
# Run live matplotlib simulation
python simulate.py --scenario fire --model models/ppo_fire_final.zip
```

## 📊 Performance Metrics

The system tracks comprehensive metrics:
- **Casualties**: Saved vs Lost ratios
- **Response Time**: Average time to reach incidents  
- **Resource Efficiency**: Utilization rates
- **Disaster Containment**: Time to control spread
- **Episode Rewards**: RL training progress

## 🔧 Configuration

Key configuration options in `config.yaml`:

### Training Parameters
```yaml
training:
  algorithm: "ppo"
  total_timesteps: 1000000
  learning_rate: 0.0003
  batch_size: 64
```

### Environment Settings  
```yaml
environment:
  map_size: [100, 100]
  num_resources:
    ambulances: 10
    fire_trucks: 8
    rescue_teams: 15
  max_casualties: 500
  time_limit: 1000
```

## 📈 Monitoring

### TensorBoard
```bash
tensorboard --logdir=logs/tensorboard
# Open: http://localhost:6006
```

### Generate Reports
```bash
python generate_report.py
# Creates: results/report.html
```

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=html
```

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/new-algorithm`
3. Make changes and test: `python -m pytest tests/`
4. Commit: `git commit -m "Add DQN algorithm implementation"`
5. Push and create Pull Request

### Adding New Algorithms
1. Create agent in `src/agents/new_agent.py`
2. Update `config.yaml` training section
3. Modify `train.py` to support new algorithm
4. Add tests in `tests/test_new_agent.py`

### Adding New Disaster Scenarios
1. Create environment in `src/environment/new_disaster_env.py`
2. Inherit from `DisasterEnvironment` base class
3. Implement scenario-specific logic
4. Add configuration in `config.yaml`

## 📄 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- Stable-Baselines3 for RL implementations
- OpenAI Gymnasium for environment framework  
- React and Material-UI for dashboard interface
- TensorBoard for training visualization

---

**🚨 Ready to save lives with AI? Start training your disaster response agents today!** 🚀