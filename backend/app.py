"""
Flask Backend API for Disaster Management Dashboard
Real-time monitoring and control interface
"""

import sys
import os

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import yaml
import logging
import json
import numpy as np
from datetime import datetime
from threading import Thread, Lock
import time

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Dashboard path (relative to project root)
dashboard_dist = os.path.join(project_root, 'dashboard', 'dist')

# Initialize Flask app
app = Flask(__name__, 
            static_folder=dashboard_dist, 
            template_folder=dashboard_dist)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# Global state
simulation_state = {
    'running': False,
    'scenario': None,
    'env': None,
    'agent': None,
    'current_step': 0,
    'episode_reward': 0,
    'statistics': {}
}
state_lock = Lock()

# Load configuration
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)


# ==================== API ROUTES ====================

@app.route('/')
def index():
    """Serve React dashboard or API info"""
    # Check if dashboard build exists
    if app.static_folder and os.path.exists(os.path.join(app.static_folder, 'index.html')):
        return send_from_directory(app.static_folder, 'index.html')
    else:
        # Return API information if dashboard not built
        return jsonify({
            'message': 'Disaster Management System API',
            'version': '1.0.0',
            'status': 'running',
            'endpoints': {
                'config': '/api/config',
                'scenarios': '/api/scenarios',
                'models': '/api/models',
                'simulation_start': '/api/simulation/start',
                'simulation_stop': '/api/simulation/stop',
                'simulation_status': '/api/simulation/status',
                'training_start': '/api/training/start',
                'results': '/api/results',
                'metrics': '/api/metrics/realtime'
            },
            'note': 'Dashboard not built. Build React app with: cd dashboard && npm run build'
        })


@app.route('/assets/<path:filename>')
def serve_assets(filename):
    """Serve static assets from dashboard build"""
    assets_dir = os.path.join(app.static_folder, 'assets')
    return send_from_directory(assets_dir, filename)


@app.route('/<path:filename>')
def serve_static(filename):
    """Serve other static files from dashboard build"""
    if app.static_folder and os.path.exists(os.path.join(app.static_folder, filename)):
        return send_from_directory(app.static_folder, filename)
    return index()


@app.route('/api/config', methods=['GET'])
def get_config():
    """Get system configuration"""
    return jsonify(config)


@app.route('/api/scenarios', methods=['GET'])
def get_scenarios():
    """Get available disaster scenarios"""
    scenarios = []
    for scenario_name, scenario_config in config['scenarios'].items():
        if scenario_config['enabled']:
            scenarios.append({
                'name': scenario_name,
                'display_name': scenario_name.capitalize(),
                'config': scenario_config
            })
    return jsonify({'scenarios': scenarios})


@app.route('/api/models', methods=['GET'])
def get_models():
    """Get list of trained models"""
    models = []
    if os.path.exists('models'):
        for filename in os.listdir('models'):
            if filename.endswith('.zip'):
                filepath = os.path.join('models', filename)
                models.append({
                    'name': filename,
                    'path': filepath,
                    'size': os.path.getsize(filepath),
                    'modified': datetime.fromtimestamp(
                        os.path.getmtime(filepath)
                    ).isoformat()
                })
    return jsonify({'models': models})


@app.route('/api/simulation/start', methods=['POST'])
def start_simulation():
    """Start a new simulation"""
    global simulation_state
    
    data = request.json
    scenario = data.get('scenario', 'earthquake')
    model_path = data.get('model_path')
    speed = data.get('speed', 1.0)
    
    with state_lock:
        if simulation_state['running']:
            return jsonify({'error': 'Simulation already running'}), 400
        
        try:
            # Lazy import environments to avoid dependency issues at startup
            from src.environment import (
                EarthquakeEnvironment,
                FloodEnvironment,
                FireEnvironment,
                PandemicEnvironment
            )
            
            # Create environment
            env_map = {
                'earthquake': EarthquakeEnvironment,
                'flood': FloodEnvironment,
                'fire': FireEnvironment,
                'pandemic': PandemicEnvironment
            }
            
            env = env_map[scenario](config, render_mode=None)
            
            # Load agent if model provided
            agent = None
            if model_path:
                from stable_baselines3 import PPO
                # Handle relative paths
                if not os.path.isabs(model_path):
                    model_path = os.path.join(project_root, model_path)
                
                logger.info(f"Loading model from: {model_path}")
                if os.path.exists(model_path):
                    agent = PPO.load(model_path, env=env)
                    logger.info(f"Model loaded successfully")
                else:
                    logger.warning(f"Model file not found: {model_path}")
            
            if agent is None:
                logger.warning("No agent loaded - using random policy")
            
            # Reset environment
            obs, info = env.reset()
            
            # Update state
            simulation_state.update({
                'running': True,
                'scenario': scenario,
                'env': env,
                'agent': agent,
                'current_step': 0,
                'episode_reward': 0,
                'statistics': info,
                'speed': speed
            })
            
            # Start simulation loop in background
            thread = Thread(target=simulation_loop, daemon=True)
            thread.start()
            
            return jsonify({
                'status': 'started',
                'scenario': scenario,
                'initial_state': serialize_observation(obs, info, env)
            })
            
        except Exception as e:
            logger.error(f"Failed to start simulation: {e}", exc_info=True)
            return jsonify({'error': str(e)}), 500


@app.route('/api/simulation/stop', methods=['POST'])
def stop_simulation():
    """Stop current simulation"""
    global simulation_state
    
    with state_lock:
        if not simulation_state['running']:
            return jsonify({'error': 'No simulation running'}), 400
        
        simulation_state['running'] = False
        simulation_state['env'] = None
        simulation_state['agent'] = None
        
    return jsonify({'status': 'stopped'})


@app.route('/api/simulation/status', methods=['GET'])
def get_simulation_status():
    """Get current simulation status"""
    with state_lock:
        return jsonify({
            'running': simulation_state['running'],
            'scenario': simulation_state['scenario'],
            'current_step': simulation_state['current_step'],
            'episode_reward': simulation_state['episode_reward'],
            'statistics': simulation_state['statistics']
        })


@app.route('/api/training/start', methods=['POST'])
def start_training():
    """Start training a new agent"""
    data = request.json
    algorithm = data.get('algorithm', 'ppo')
    scenario = data.get('scenario', 'earthquake')
    episodes = data.get('episodes', 10000)
    
    # Start training in background
    def train_async():
        import subprocess
        cmd = f'python train.py --algorithm {algorithm} --scenario {scenario} --episodes {episodes}'
        subprocess.run(cmd, shell=True)
    
    thread = Thread(target=train_async, daemon=True)
    thread.start()
    
    return jsonify({
        'status': 'training_started',
        'algorithm': algorithm,
        'scenario': scenario,
        'episodes': episodes
    })


@app.route('/api/results', methods=['GET'])
def get_results():
    """Get evaluation results"""
    results = []
    if os.path.exists('results'):
        for filename in os.listdir('results'):
            if filename.endswith('.json'):
                with open(os.path.join('results', filename), 'r') as f:
                    results.append(json.load(f))
    return jsonify({'results': results})


@app.route('/api/metrics/realtime', methods=['GET'])
def get_realtime_metrics():
    """Get real-time performance metrics"""
    with state_lock:
        if not simulation_state['running'] or not simulation_state['env']:
            return jsonify({'error': 'No simulation running'}), 400
        
        env = simulation_state['env']
        
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'step': simulation_state['current_step'],
            'casualties_saved': simulation_state['statistics'].get('casualties_saved', 0),
            'casualties_lost': simulation_state['statistics'].get('casualties_lost', 0),
            'total_casualties': simulation_state['statistics'].get('total_casualties', 0),
            'disaster_intensity': simulation_state['statistics'].get('disaster_intensity', 0),
            'resources_active': simulation_state['statistics'].get('resources_active', 0),
            'episode_reward': simulation_state['episode_reward']
        }
        
        return jsonify(metrics)


# ==================== WEBSOCKET HANDLERS ====================

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    logger.info('Client connected')
    emit('connection_response', {'status': 'connected'})


@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    logger.info('Client disconnected')


@socketio.on('request_update')
def handle_update_request():
    """Handle client request for simulation update"""
    with state_lock:
        if simulation_state['running'] and simulation_state['env']:
            obs = simulation_state['env']._get_observation()
            info = simulation_state['env']._get_info()
            emit('simulation_update', serialize_observation(obs, info))


# ==================== HELPER FUNCTIONS ====================

def serialize_observation(obs, info: dict, env) -> dict:
    """Convert observation to JSON-serializable format"""
    serialized = {
        'observation': {},
        'info': {}
    }
    
    # Handle observation (might be array or dict)
    if isinstance(obs, dict):
        for key, value in obs.items():
            if isinstance(value, np.ndarray):
                serialized['observation'][key] = value.tolist()
            else:
                serialized['observation'][key] = value
    elif isinstance(obs, np.ndarray):
        serialized['observation']['raw'] = obs.tolist()
        
        # Try to extract structured data from environment
        try:
            if hasattr(env, 'casualty_map'):
                serialized['observation']['casualty_map'] = env.casualty_map.flatten().tolist()
            if hasattr(env, 'disaster_map'):
                serialized['observation']['disaster_map'] = env.disaster_map.flatten().tolist()
            if hasattr(env, 'fire_map'):
                serialized['observation']['disaster_map'] = env.fire_map.flatten().tolist()
            if hasattr(env, 'resource_positions'):
                serialized['observation']['resource_positions'] = env.resource_positions.tolist()
            if hasattr(env, 'resource_availability'):
                serialized['observation']['resource_availability'] = env.resource_availability.tolist()
        except Exception as e:
            logger.debug(f"Could not extract environment maps: {e}")
    
    # Process info dict
    for key, value in info.items():
        if isinstance(value, (np.ndarray, list)):
            serialized['info'][key] = value if isinstance(value, list) else value.tolist()
        elif isinstance(value, (int, float, np.number)):
            serialized['info'][key] = float(value)
        else:
            serialized['info'][key] = value
    
    # Add metrics for frontend
    serialized['info']['total_reward'] = float(simulation_state.get('episode_reward', 0))
    serialized['info']['casualties_saved'] = int(info.get('casualties_saved', 0))
    serialized['info']['casualties_lost'] = int(info.get('casualties_lost', 0))
    serialized['info']['total_casualties'] = int(info.get('total_casualties', 0))
    serialized['info']['disaster_intensity'] = float(info.get('disaster_intensity', 0))
    
    # Calculate resources used
    resources_active = int(info.get('resources_active', 0))
    total_resources = len(env.resource_availability) if hasattr(env, 'resource_availability') else 33
    serialized['info']['resources_used'] = int(total_resources - resources_active)
    serialized['info']['resources_active'] = resources_active
    serialized['info']['total_resources'] = total_resources
    
    return serialized


def simulation_loop():
    """Background simulation loop"""
    global simulation_state
    
    logger.info("Simulation loop started")
    
    while True:
        with state_lock:
            if not simulation_state['running']:
                break
            
            env = simulation_state['env']
            agent = simulation_state['agent']
            
            if env is None:
                break
            
            try:
                # Get observation
                obs = env._get_observation()
                
                # Get action from agent or random
                if agent is not None:
                    action, _ = agent.predict(obs, deterministic=True)
                else:
                    action = env.action_space.sample()
                
                # Step environment
                obs, reward, terminated, truncated, info = env.step(action)
                
                # Log significant events
                if info.get('casualties_saved', 0) > 0:
                    logger.info(f"💚 Step {simulation_state['current_step']}: Rescued {info['casualties_saved']} casualties!")
                if info.get('casualties_lost', 0) > 0:
                    logger.info(f"❌ Step {simulation_state['current_step']}: Lost {info['casualties_lost']} casualties")
                
                # Update state
                simulation_state['current_step'] += 1
                simulation_state['episode_reward'] += reward
                simulation_state['statistics'] = info
                
                # Emit update to clients
                socketio.emit('simulation_update', serialize_observation(obs, info, env))
                
                # Check if episode ended
                if terminated or truncated:
                    logger.info(f"Episode ended at step {simulation_state['current_step']}")
                    logger.info(f"Total reward: {simulation_state['episode_reward']:.2f}")
                    
                    # Reset for new episode
                    obs, info = env.reset()
                    simulation_state['current_step'] = 0
                    simulation_state['episode_reward'] = 0
                    
                    socketio.emit('episode_end', {
                        'statistics': info,
                        'final_reward': simulation_state['episode_reward']
                    })
                
            except Exception as e:
                logger.error(f"Simulation error: {e}", exc_info=True)
                simulation_state['running'] = False
                break
        
        # Control simulation speed
        time.sleep(1.0 / simulation_state.get('speed', 1.0))
    
    logger.info("Simulation loop ended")


# ==================== MAIN ====================

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    logger.info("="*70)
    logger.info("DISASTER MANAGEMENT SYSTEM - API SERVER")
    logger.info("="*70)
    logger.info(f"Server starting on http://localhost:5000")
    logger.info("Press Ctrl+C to stop")
    logger.info("="*70)
    
    # Run server
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)
