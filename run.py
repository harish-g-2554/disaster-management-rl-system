"""
Quick Run Script - Easiest way to start using the system
"""

import subprocess
import sys
import os

def print_banner():
    banner = """
    ╔════════════════════════════════════════════════════════╗
    ║                                                         ║
    ║     DISASTER RL SYSTEM - QUICK START                    ║
    ║                                                         ║
    ╚════════════════════════════════════════════════════════╝
    """
    print(banner)

def check_environment():
    """Check if virtual environment is activated"""
    if not hasattr(sys, 'real_prefix') and not (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("⚠️  Virtual environment not detected!")
        print("\nPlease activate your virtual environment first:")
        print("  Windows: .\\venv\\Scripts\\activate")
        print("  Linux/Mac: source venv/bin/activate")
        print("\nOr create one:")
        print("  python -m venv venv")
        response = input("\nContinue anyway? [y/N]: ")
        if response.lower() != 'y':
            sys.exit(0)

def check_dependencies():
    """Check if dependencies are installed"""
    try:
        import torch
        import gymnasium
        import stable_baselines3
        print("✅ Dependencies found!")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("\nInstalling dependencies...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)
            print("✅ Dependencies installed!")
            return True
        except:
            print("❌ Failed to install dependencies")
            print("Please run: pip install -r requirements.txt")
            return False

def run_quick_test():
    """Run a quick test"""
    print("\n🧪 Running quick test...")
    try:
        from src.environment import EarthquakeEnvironment
        import yaml
        
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        env = EarthquakeEnvironment(config)
        obs, info = env.reset()
        print("✅ Environment test passed!")
        
        # Take a few steps
        for i in range(5):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
        
        print(f"✅ Simulation test passed! (Reward: {reward:.2f})")
        return True
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

def main():
    print_banner()
    
    print("Checking environment...")
    check_environment()
    
    print("\nChecking dependencies...")
    if not check_dependencies():
        sys.exit(1)
    
    print("\nRunning tests...")
    if not run_quick_test():
        print("\n⚠️  Tests failed. Please check INSTALLATION.md for troubleshooting.")
        sys.exit(1)
    
    print("\n" + "="*60)
    print("✅ SYSTEM READY!")
    print("="*60)
    
    print("\nWhat would you like to do?\n")
    print("1. 🏋️  Quick Train (5000 episodes, ~30 min)")
    print("2. 📊 Launch Dashboard")
    print("3. 🎮 Interactive Menu (main.py)")
    print("4. 📚 View Documentation")
    print("5. 🧪 Run Full Tests")
    print("0. Exit")
    
    choice = input("\nEnter choice [1-5]: ").strip()
    
    if choice == '1':
        print("\n🏋️  Starting quick training...")
        print("This will train PPO on earthquake scenario for 5000 episodes")
        print("Estimated time: 30-60 minutes\n")
        subprocess.run([
            sys.executable, "train.py",
            "--algorithm", "ppo",
            "--scenario", "earthquake",
            "--episodes", "5000",
            "--evaluate"
        ])
    
    elif choice == '2':
        print("\n📊 Launching dashboard...")
        print("Opening Flask backend...")
        print("Dashboard will be at http://localhost:5000\n")
        subprocess.run([sys.executable, "backend/app.py"])
    
    elif choice == '3':
        print("\n🎮 Launching interactive menu...\n")
        subprocess.run([sys.executable, "main.py"])
    
    elif choice == '4':
        print("\n📚 Documentation Files:\n")
        docs = [
            ("README.md", "Complete project documentation"),
            ("QUICKSTART.md", "Quick start guide"),
            ("INSTALLATION.md", "Installation & troubleshooting"),
            ("PROJECT_GUIDE.md", "Thesis preparation guide"),
            ("PROJECT_SUMMARY.md", "Project summary")
        ]
        for filename, description in docs:
            print(f"  📄 {filename:<25} - {description}")
        print("\nOpen any file to read the documentation!")
    
    elif choice == '5':
        print("\n🧪 Running full test suite...")
        subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"])
    
    else:
        print("\n👋 Thank you for using Disaster RL System!")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n🛑 Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Please check INSTALLATION.md for troubleshooting")
