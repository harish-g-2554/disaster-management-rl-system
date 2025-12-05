"""
Main Application Entry Point
Launch the complete disaster management system
"""

import argparse
import yaml
import logging
import os
import sys
from pathlib import Path
import threading
import webbrowser
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = 'config.yaml'):
    """Load configuration"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def check_dependencies():
    """Check if all required dependencies are installed"""
    required_packages = [
        'numpy', 'torch', 'gymnasium', 'stable_baselines3',
        'flask', 'flask_cors', 'matplotlib', 'seaborn', 'plotly'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        logger.error(f"Missing required packages: {', '.join(missing_packages)}")
        logger.error("Please install with: pip install -r requirements.txt")
        return False
    
    return True


def create_directory_structure():
    """Create necessary directories"""
    directories = [
        'models', 'logs', 'logs/training', 'logs/evaluation',
        'logs/tensorboard', 'results', 'data', 'data/maps',
        'data/scenarios', 'data/historical'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Created directory: {directory}")


def print_banner():
    """Print application banner"""
    banner = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                                 ║
    ║     INTELLIGENT DISASTER RESOURCE ALLOCATION SYSTEM (IDRAS)     ║
    ║                                                                 ║
    ║            Advanced RL for Disaster Management                  ║
    ║                                                                 ║
    ╚═══════════════════════════════════════════════════════════════╝
    
    🚨 Multi-Agent RL System
    🌊 Earthquake | Flood | Fire | Pandemic Simulations
    🤖 PPO | DQN | A3C Algorithms
    📊 Real-time Dashboard & Analytics
    
    """
    print(banner)


def print_menu():
    """Print main menu"""
    menu = """
    ═══════════════════════════════════════════════════════════════
                            MAIN MENU
    ═══════════════════════════════════════════════════════════════
    
    1. 🏋️  Train New Agent
    2. 🎯  Evaluate Trained Agent
    3. 🆚  Compare Multiple Agents
    4. 🏃  Run Live Simulation
    5. 📊  Launch Dashboard
    6. 📈  View TensorBoard
    7. 🧪  Run Benchmarks
    8. 📝  Generate Report
    9. ℹ️   System Information
    0. 🚪  Exit
    
    ═══════════════════════════════════════════════════════════════
    """
    print(menu)


def train_agent():
    """Train a new agent"""
    print("\n🏋️  TRAINING NEW AGENT\n")
    print("Available algorithms: PPO, DQN, A3C")
    algorithm = input("Select algorithm [ppo]: ").strip().lower() or 'ppo'
    
    print("\nAvailable scenarios: earthquake, flood, fire, pandemic")
    scenario = input("Select scenario [earthquake]: ").strip().lower() or 'earthquake'
    
    episodes = input("Number of episodes [10000]: ").strip() or '10000'
    
    print(f"\n🚀 Starting training: {algorithm.upper()} on {scenario}")
    print(f"   Episodes: {episodes}")
    print("\nPress Ctrl+C to stop training\n")
    
    os.system(f'python train.py --algorithm {algorithm} --scenario {scenario} --episodes {episodes} --evaluate')


def evaluate_agent():
    """Evaluate a trained agent"""
    print("\n🎯  EVALUATE TRAINED AGENT\n")
    
    # List available models
    if os.path.exists('models'):
        models = [f for f in os.listdir('models') if f.endswith('.zip')]
        if models:
            print("Available models:")
            for i, model in enumerate(models, 1):
                print(f"  {i}. {model}")
            print()
        else:
            print("❌ No trained models found. Please train a model first.\n")
            return
    
    model_path = input("Enter model path (or number): ").strip()
    
    # If number provided, get corresponding model
    if model_path.isdigit():
        idx = int(model_path) - 1
        if 0 <= idx < len(models):
            model_path = f"models/{models[idx]}"
    elif not model_path.startswith('models/'):
        model_path = f"models/{model_path}"
    
    episodes = input("Number of episodes [100]: ").strip() or '100'
    
    print(f"\n🎯 Evaluating: {model_path}")
    os.system(f'python evaluate.py --model {model_path} --episodes {episodes}')


def compare_agents():
    """Compare multiple agents"""
    print("\n🆚  COMPARE MULTIPLE AGENTS\n")
    print("This will evaluate each trained model on its respective scenario\n")
    
    # List available models
    models = []
    if os.path.exists('models'):
        for f in os.listdir('models'):
            if f.endswith('_final.zip'):
                models.append(f)
    
    if not models:
        print("❌ No trained models found. Train some models first!\n")
        return
    
    print(f"Found {len(models)} trained model(s):")
    for m in models:
        print(f"  - {m}")
    print()
    
    confirm = input("Continue with evaluation? [y/N]: ").strip().lower()
    if confirm == 'y':
        print("\n🔄 Running model evaluations...")
        # Evaluate each model on its own scenario
        for model in models:
            if 'earthquake' in model:
                print(f"\n📊 Evaluating {model} on earthquake scenario...")
                os.system(f'python evaluate.py --model models/{model} --scenario earthquake --episodes 10')
            elif 'flood' in model:
                print(f"\n📊 Evaluating {model} on flood scenario...")
                os.system(f'python evaluate.py --model models/{model} --scenario flood --episodes 10')
            elif 'fire' in model:
                print(f"\n📊 Evaluating {model} on fire scenario...")
                os.system(f'python evaluate.py --model models/{model} --scenario fire --episodes 10')
            elif 'pandemic' in model:
                print(f"\n📊 Evaluating {model} on pandemic scenario...")
                os.system(f'python evaluate.py --model models/{model} --scenario pandemic --episodes 10')
    else:
        print("Cancelled.")


def run_simulation():
    """Run live simulation"""
    print("\n🏃  RUN LIVE SIMULATION\n")
    print("Available scenarios: earthquake, flood, fire, pandemic")
    scenario = input("Select scenario [earthquake]: ").strip().lower() or 'earthquake'
    
    print("\n🎬 Starting live simulation...")
    print("Close the window to stop\n")
    
    os.system(f'python simulate.py --scenario {scenario} --render')


def launch_dashboard():
    """Launch web dashboard"""
    print("\n📊  LAUNCHING DASHBOARD\n")
    print("Starting Flask backend and React frontend...")
    print("Dashboard will open in your browser\n")
    print("Press Ctrl+C to stop the server\n")
    
    # Start Flask backend in a thread
    def start_backend():
        os.system('python backend/app.py')
    
    backend_thread = threading.Thread(target=start_backend, daemon=True)
    backend_thread.start()
    
    # Wait a bit for backend to start
    import time
    time.sleep(3)
    
    # Open browser
    webbrowser.open('http://localhost:5000')
    
    print("✅ Dashboard running at http://localhost:5000")
    print("Press Ctrl+C to stop\n")
    
    try:
        backend_thread.join()
    except KeyboardInterrupt:
        print("\n🛑 Stopping dashboard...")


def view_tensorboard():
    """Launch TensorBoard"""
    print("\n📈  LAUNCHING TENSORBOARD\n")
    print("TensorBoard will open in your browser")
    print("Press Ctrl+C to stop\n")
    
    os.system('tensorboard --logdir=logs/tensorboard')


def run_benchmarks():
    """Run comprehensive benchmarks"""
    print("\n🧪  RUN BENCHMARKS\n")
    print("This will benchmark all algorithms on all scenarios")
    print("⚠️  This may take several hours\n")
    
    confirm = input("Continue? [y/N]: ").strip().lower()
    if confirm == 'y':
        runs = input("Number of runs per algorithm [50]: ").strip() or '50'
        print(f"\n🔬 Running benchmarks with {runs} runs each...")
        os.system(f'python benchmark.py --algorithms all --scenarios all --runs {runs}')
    else:
        print("Cancelled.")


def generate_report():
    """Generate performance report"""
    print("\n📝  GENERATE REPORT\n")
    
    if not os.path.exists('results') or not os.listdir('results'):
        print("❌ No results found. Please run evaluation or benchmarks first.\n")
        return
    
    print("📊 Generating comprehensive report...")
    os.system('python generate_report.py --results results/*.json')
    print("\n✅ Report generated in results/report.html")


def system_info():
    """Display system information"""
    import torch
    import platform
    
    print("\n" + "="*70)
    print("SYSTEM INFORMATION")
    print("="*70)
    
    print(f"\n🖥️  Platform:")
    print(f"   OS: {platform.system()} {platform.release()}")
    print(f"   Python: {sys.version.split()[0]}")
    
    print(f"\n🔧  Hardware:")
    print(f"   CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    print(f"\n📦  Key Dependencies:")
    try:
        import numpy as np
        print(f"   NumPy: {np.__version__}")
    except: pass
    
    try:
        print(f"   PyTorch: {torch.__version__}")
    except: pass
    
    try:
        import gymnasium as gym
        print(f"   Gymnasium: {gym.__version__}")
    except: pass
    
    try:
        import stable_baselines3
        print(f"   Stable-Baselines3: {stable_baselines3.__version__}")
    except: pass
    
    print(f"\n📁  Project Structure:")
    for directory in ['models', 'logs', 'results', 'data']:
        if os.path.exists(directory):
            count = len(os.listdir(directory))
            print(f"   {directory}: {count} files")
    
    print("\n" + "="*70 + "\n")


def interactive_mode():
    """Interactive menu mode"""
    print_banner()
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Create directory structure
    create_directory_structure()
    
    while True:
        print_menu()
        choice = input("Enter your choice: ").strip()
        
        if choice == '1':
            train_agent()
        elif choice == '2':
            evaluate_agent()
        elif choice == '3':
            compare_agents()
        elif choice == '4':
            run_simulation()
        elif choice == '5':
            launch_dashboard()
        elif choice == '6':
            view_tensorboard()
        elif choice == '7':
            run_benchmarks()
        elif choice == '8':
            generate_report()
        elif choice == '9':
            system_info()
        elif choice == '0':
            print("\n👋 Thank you for using IDRAS!\n")
            break
        else:
            print("\n❌ Invalid choice. Please try again.\n")
        
        if choice != '0':
            input("\nPress Enter to continue...")


def main():
    parser = argparse.ArgumentParser(
        description='Intelligent Disaster Resource Allocation System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                     # Interactive mode
  python main.py --train ppo         # Quick train PPO
  python main.py --dashboard         # Launch dashboard only
  python main.py --tensorboard       # Launch TensorBoard only
        """
    )
    
    parser.add_argument('--train', type=str, help='Quick train (algorithm name)')
    parser.add_argument('--dashboard', action='store_true', help='Launch dashboard')
    parser.add_argument('--tensorboard', action='store_true', help='Launch TensorBoard')
    parser.add_argument('--benchmark', action='store_true', help='Run benchmarks')
    
    args = parser.parse_args()
    
    try:
        if args.train:
            train_agent()
        elif args.dashboard:
            launch_dashboard()
        elif args.tensorboard:
            view_tensorboard()
        elif args.benchmark:
            run_benchmarks()
        else:
            interactive_mode()
    except KeyboardInterrupt:
        print("\n\n🛑 Operation cancelled by user\n")
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
