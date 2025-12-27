

import sys
import os

def test_imports():
    """Test that all required packages are installed."""
    print("Testing imports...")
    try:
        import gymnasium
        print("✓ gymnasium")
    except ImportError:
        print("✗ gymnasium - Run: pip install gymnasium")
        return False

    try:
        import stable_baselines3
        print("✓ stable-baselines3")
    except ImportError:
        print("✗ stable-baselines3 - Run: pip install stable-baselines3")
        return False

    try:
        import torch
        print("✓ torch")
    except ImportError:
        print("✗ torch - Run: pip install torch")
        return False

    try:
        import tensorboard
        print("✓ tensorboard")
    except ImportError:
        print("✗ tensorboard - Run: pip install tensorboard")
        return False

    try:
        import yaml
        print("✓ pyyaml")
    except ImportError:
        print("✗ pyyaml - Run: pip install pyyaml")
        return False

    try:
        import numpy
        print("✓ numpy")
    except ImportError:
        print("✗ numpy - Run: pip install numpy")
        return False

    try:
        import matplotlib
        print("✓ matplotlib")
    except ImportError:
        print("✗ matplotlib - Run: pip install matplotlib")
        return False

    return True


def test_config_files():
    """Test that config files exist and are valid."""
    print("\nTesting config files...")
    configs = [
        '../config/config_baseline.yaml',
        '../config/config_custom.yaml',
        '../config/config_extension.yaml'
    ]

    for config_path in configs:
        if not os.path.exists(config_path):
            print(f"✗ {config_path} not found")
            return False

        try:
            from utils import load_config
            cfg = load_config(config_path)
            required_keys = ['environment', 'algorithm', 'timesteps', 'checkpoint_freq', 'num_trials']
            for key in required_keys:
                if key not in cfg:
                    print(f"✗ {config_path} missing key: {key}")
                    return False
            print(f"✓ {config_path}")
        except Exception as e:
            print(f"✗ {config_path}: {e}")
            return False

    return True


def test_environment():
    """Test that the CartPole environment can be created."""
    print("\nTesting environment...")
    try:
        import gymnasium as gym
        env = gym.make('CartPole-v1')
        obs, info = env.reset()
        print(f"✓ CartPole-v1 created")
        print(f"  Observation space: {env.observation_space}")
        print(f"  Action space: {env.action_space}")
        env.close()
        return True
    except Exception as e:
        print(f"✗ CartPole-v1: {e}")
        return False


def test_custom_wrapper():
    """Test the custom reward wrapper."""
    print("\nTesting custom reward wrapper...")
    try:
        import gymnasium as gym
        from custom_env_wrapper import CustomRewardWrapper

        env = gym.make('CartPole-v1')
        wrapped_env = CustomRewardWrapper(env, {})
        obs, info = wrapped_env.reset()

        # Take a step
        action = wrapped_env.action_space.sample()
        obs, reward, done, truncated, info = wrapped_env.step(action)

        print(f"✓ CustomRewardWrapper works")
        print(f"  Sample reward: {reward:.2f}")
        wrapped_env.close()
        return True
    except Exception as e:
        print(f"✗ CustomRewardWrapper: {e}")
        return False


def test_algorithm():
    """Test that DQN can be created and trained for a few steps."""
    print("\nTesting DQN algorithm (quick test)...")
    try:
        import gymnasium as gym
        from stable_baselines3 import DQN

        env = gym.make('CartPole-v1')
        model = DQN("MlpPolicy", env, verbose=0)

        # Train for just 100 steps as a test
        model.learn(total_timesteps=100)

        # Test prediction
        obs, info = env.reset()
        action, _states = model.predict(obs, deterministic=True)

        print(f"✓ DQN algorithm works")
        print(f"  Can train and predict")
        env.close()
        return True
    except Exception as e:
        print(f"✗ DQN algorithm: {e}")
        return False


def test_directories():
    """Test that directories can be created."""
    print("\nTesting directory creation...")
    try:
        test_dirs = [
            '../results/test',
            '../logs/test',
            '../plots'
        ]

        for directory in test_dirs:
            os.makedirs(directory, exist_ok=True)

        print("✓ Directories can be created")

        # Clean up test directories
        import shutil
        shutil.rmtree('../results/test', ignore_errors=True)
        shutil.rmtree('../logs/test', ignore_errors=True)

        return True
    except Exception as e:
        print(f"✗ Directory creation: {e}")
        return False


def run_quick_training_test():
    """Run a very quick training test (1000 steps)."""
    print("\nRunning quick training test (1000 steps)...")
    try:
        import gymnasium as gym
        from stable_baselines3 import DQN
        from custom_env_wrapper import CustomRewardWrapper
        from utils import load_config

        # Test baseline
        env = gym.make('CartPole-v1')
        model = DQN("MlpPolicy", env, verbose=0)
        model.learn(total_timesteps=1000)
        print("✓ Baseline training works")
        env.close()

        # Test custom reward
        env = gym.make('CartPole-v1')
        env = CustomRewardWrapper(env, {})
        model = DQN("MlpPolicy", env, verbose=0)
        model.learn(total_timesteps=1000)
        print("✓ Custom reward training works")
        env.close()

        return True
    except Exception as e:
        print(f"✗ Training test: {e}")
        return False


def main():
    """Run all tests."""
    print("="*60)
    print("PROJECT SETUP VERIFICATION")
    print("="*60)

    tests = [
        ("Imports", test_imports),
        ("Config Files", test_config_files),
        ("Environment", test_environment),
        ("Custom Wrapper", test_custom_wrapper),
        ("Directories", test_directories),
        ("Algorithm", test_algorithm),
        ("Quick Training", run_quick_training_test)
    ]

    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ {test_name} failed with exception: {e}")
            results.append((test_name, False))

    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")

    print(f"\n{passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed! You're ready to run experiments.")
        print("\nNext steps:")
        print("  1. Run full training: python run_all.py --all")
        print("  2. Or run individual experiments:")
        print("     - python train_baseline.py")
        print("     - python train_custom_reward.py")
        print("     - python train_extension.py")
        return True
    else:
        print("\n⚠️  Some tests failed. Please fix the issues above.")
        print("   Try: pip install -r ../requirements.txt")
        return False


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)

