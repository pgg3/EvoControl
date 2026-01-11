#!/usr/bin/env python
# Copyright (c) 2025 Ping Guo
# Licensed under the MIT License

"""
PPO Baseline Training for LunarLander-v3

This script trains a PPO agent on LunarLander-v3 to serve as a baseline
for comparing with LLM-driven evolution methods.

Usage:
    python train_ppo.py
    python train_ppo.py --timesteps 500000 --seed 42
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy


def train_ppo(
    total_timesteps: int = 1_000_000,
    seed: int = 42,
    output_dir: Path = Path("./experiments/ppo"),
    eval_freq: int = 10000,
    n_eval_episodes: int = 10,
):
    """
    Train a PPO agent on LunarLander-v3.

    Args:
        total_timesteps: Total training timesteps
        seed: Random seed
        output_dir: Directory to save results
        eval_freq: Evaluation frequency
        n_eval_episodes: Episodes per evaluation

    Returns:
        dict: Training results
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = output_dir / f"seed{seed}_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Create environments
    env = gym.make("LunarLander-v3")
    eval_env = gym.make("LunarLander-v3")

    # Create PPO model (use CPU for MLP policy - more efficient than GPU)
    model = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        verbose=1,
        device="cpu",
        tensorboard_log=str(exp_dir / "tensorboard"),
    )

    # Setup evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(exp_dir / "best_model"),
        log_path=str(exp_dir / "eval_logs"),
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
    )

    print("=" * 60)
    print("PPO Training on LunarLander-v3")
    print("=" * 60)
    print(f"Total timesteps: {total_timesteps}")
    print(f"Seed: {seed}")
    print(f"Output: {exp_dir}")
    print("=" * 60)

    # Train
    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        progress_bar=True,
    )

    # Save final model
    model.save(exp_dir / "final_model")

    # Final evaluation
    mean_reward, std_reward = evaluate_policy(
        model,
        eval_env,
        n_eval_episodes=100,
        deterministic=True,
    )

    # Calculate success rate (reward > 200 is typically considered success)
    eval_env_test = gym.make("LunarLander-v3")
    successes = 0
    rewards = []
    for _ in range(100):
        obs, _ = eval_env_test.reset(seed=seed)
        done = False
        episode_reward = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = eval_env_test.step(action)
            episode_reward += reward
            done = terminated or truncated
        rewards.append(episode_reward)
        if episode_reward >= 200:
            successes += 1

    success_rate = successes / 100

    # Save results
    results = {
        "method": "PPO",
        "seed": seed,
        "total_timesteps": total_timesteps,
        "mean_reward": float(mean_reward),
        "std_reward": float(std_reward),
        "success_rate": success_rate,
        "all_rewards": rewards,
        "timestamp": timestamp,
    }

    with open(exp_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)
    print(f"Mean Reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    print(f"Success Rate: {success_rate * 100:.1f}%")
    print(f"Results saved to: {exp_dir}")
    print("=" * 60)

    env.close()
    eval_env.close()
    eval_env_test.close()

    return results


def run_multiple_seeds(seeds: list, **kwargs):
    """Run PPO training with multiple seeds."""
    all_results = []

    for seed in seeds:
        print(f"\n{'#' * 60}")
        print(f"# Running PPO with seed {seed}")
        print(f"{'#' * 60}\n")

        result = train_ppo(seed=seed, **kwargs)
        all_results.append(result)

    # Aggregate results
    mean_rewards = [r["mean_reward"] for r in all_results]
    success_rates = [r["success_rate"] for r in all_results]

    summary = {
        "n_seeds": len(seeds),
        "seeds": seeds,
        "avg_mean_reward": float(np.mean(mean_rewards)),
        "std_mean_reward": float(np.std(mean_rewards)),
        "avg_success_rate": float(np.mean(success_rates)),
        "std_success_rate": float(np.std(success_rates)),
    }

    print("\n" + "=" * 60)
    print("MULTI-SEED SUMMARY")
    print("=" * 60)
    print(f"Seeds: {seeds}")
    print(f"Avg Reward: {summary['avg_mean_reward']:.2f} +/- {summary['std_mean_reward']:.2f}")
    print(f"Avg Success Rate: {summary['avg_success_rate'] * 100:.1f}%")
    print("=" * 60)

    # Save summary
    output_dir = kwargs.get("output_dir", Path("./experiments/ppo"))
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return all_results, summary


def main():
    parser = argparse.ArgumentParser(description="Train PPO on LunarLander-v3")
    parser.add_argument(
        "--timesteps",
        type=int,
        default=1_000_000,
        help="Total training timesteps (default: 1M)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Single random seed (if not specified, runs 5 seeds)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=5,
        help="Number of seeds to run (default: 5, ignored if --seed is specified)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./experiments/ppo",
        help="Output directory (default: ./experiments/ppo)",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=10000,
        help="Evaluation frequency (default: 10000)",
    )

    args = parser.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.seed is not None:
        # Single seed
        train_ppo(
            total_timesteps=args.timesteps,
            seed=args.seed,
            output_dir=output_dir,
            eval_freq=args.eval_freq,
        )
    else:
        # Multiple seeds
        seeds = list(range(args.seeds))
        run_multiple_seeds(
            seeds=seeds,
            total_timesteps=args.timesteps,
            output_dir=output_dir,
            eval_freq=args.eval_freq,
        )


if __name__ == "__main__":
    main()
