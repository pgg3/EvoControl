#!/usr/bin/env python
# Copyright (c) 2025 Ping Guo
# Licensed under the MIT License

"""
Experiment Runner for LunarLander Control Policy Evolution

This script runs experiments comparing FunSearch, EoH, and EvoEngineer
on the LunarLander-v3 control task.

Usage:
    python run_experiments.py --method all --seeds 5
    python run_experiments.py --method evoengineer --seeds 1 --debug
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def run_single_experiment(
    method: str,
    seed: int,
    output_dir: Path,
    max_generations: int = 20,
    pop_size: int = 10,
    num_episodes: int = 10,
    max_samples: int = 45,
    debug: bool = False,
):
    """
    Run a single evolution experiment.

    Args:
        method: One of 'funsearch', 'eoh', 'evoengineer'
        seed: Random seed
        output_dir: Directory to save results
        max_generations: Maximum evolution generations
        pop_size: Population size
        num_episodes: Episodes per evaluation
        max_samples: Maximum number of samples (LLM calls)
        debug: If True, use mock evaluation

    Returns:
        dict: Experiment results
    """
    import evotoolkit
    from evotoolkit.task.python_task.control_box2d import (
        EoHControlInterface,
        EvoEngineerControlInterface,
        FunSearchControlInterface,
        LunarLanderTask,
    )
    from evotoolkit.tools.llm import HttpsApi

    # Create task
    task = LunarLanderTask(
        num_episodes=num_episodes,
        seed=seed,
        use_mock=debug,
        timeout_seconds=60.0,
    )

    # Create interface based on method
    if method == "funsearch":
        interface = FunSearchControlInterface(task)
    elif method == "eoh":
        interface = EoHControlInterface(task)
    elif method == "evoengineer":
        interface = EvoEngineerControlInterface(task)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Configure LLM API
    api_url = os.getenv("OPENAI_API_URL", "https://api.openai.com/v1/chat/completions")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key and not debug:
        raise ValueError("OPENAI_API_KEY environment variable not set. Copy .env.example to .env and fill in your key.")

    llm_api = HttpsApi(
        api_url=api_url,
        key=api_key or "mock-key",
        model="gpt-4o",
    )

    # Run experiment directory
    exp_dir = output_dir / f"{method}_seed{seed}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Run evolution
    print(f"\n{'='*60}")
    print(f"Running {method} with seed {seed}")
    print(f"Output: {exp_dir}")
    print(f"{'='*60}\n")

    start_time = time.time()

    best_solution = evotoolkit.solve(
        interface=interface,
        output_path=str(exp_dir),
        running_llm=llm_api,
        max_generations=max_generations,
        max_sample_nums=max_samples,
        pop_size=pop_size,
    )

    end_time = time.time()

    # Collect results
    results = {
        "method": method,
        "seed": seed,
        "best_score": best_solution.evaluation_res.score,
        "best_code": best_solution.sol_string,
        "runtime_seconds": end_time - start_time,
        "max_generations": max_generations,
        "max_samples": max_samples,
        "pop_size": pop_size,
        "num_episodes": num_episodes,
    }

    if best_solution.evaluation_res.additional_info:
        info = best_solution.evaluation_res.additional_info
        results["success_rate"] = info.get("success_rate", None)
        results["avg_reward"] = info.get("avg_reward", None)
        results["std_reward"] = info.get("std_reward", None)

    # Save results
    with open(exp_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    with open(exp_dir / "best_policy.py", "w") as f:
        f.write(best_solution.sol_string)

    return results


def run_all_experiments(
    methods: list,
    seeds: list,
    output_dir: Path,
    **kwargs,
):
    """
    Run experiments for all methods and seeds.

    Args:
        methods: List of methods to run
        seeds: List of random seeds
        output_dir: Base output directory
        **kwargs: Additional arguments for run_single_experiment

    Returns:
        list: All experiment results
    """
    all_results = []

    for method in methods:
        for seed in seeds:
            try:
                result = run_single_experiment(
                    method=method,
                    seed=seed,
                    output_dir=output_dir,
                    **kwargs,
                )
                all_results.append(result)
                print(f"\n✓ {method} seed={seed}: score={result['best_score']:.2f}")
            except Exception as e:
                print(f"\n✗ {method} seed={seed}: FAILED - {e}")
                all_results.append({
                    "method": method,
                    "seed": seed,
                    "error": str(e),
                })

    return all_results


def generate_summary(results: list, output_dir: Path):
    """Generate summary statistics and save to file."""
    # Group by method
    by_method = {}
    for r in results:
        if "error" in r:
            continue
        method = r["method"]
        if method not in by_method:
            by_method[method] = []
        by_method[method].append(r)

    # Compute statistics
    summary = {}
    for method, runs in by_method.items():
        scores = [r["best_score"] for r in runs]
        summary[method] = {
            "n_runs": len(runs),
            "mean_score": float(np.mean(scores)),
            "std_score": float(np.std(scores)),
            "min_score": float(np.min(scores)),
            "max_score": float(np.max(scores)),
            "success_rates": [r.get("success_rate") for r in runs],
        }

    # Print summary
    print("\n" + "="*60)
    print("EXPERIMENT SUMMARY")
    print("="*60)

    for method, stats in summary.items():
        print(f"\n{method.upper()}:")
        print(f"  Runs: {stats['n_runs']}")
        print(f"  Score: {stats['mean_score']:.2f} ± {stats['std_score']:.2f}")
        print(f"  Range: [{stats['min_score']:.2f}, {stats['max_score']:.2f}]")

    # Save summary
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary saved to: {output_dir / 'summary.json'}")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run LunarLander control evolution experiments"
    )
    parser.add_argument(
        "--method",
        type=str,
        default="all",
        choices=["funsearch", "eoh", "evoengineer", "all"],
        help="Evolution method to run (default: all)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=5,
        help="Number of random seeds (default: 5)",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=20,
        help="Maximum generations (default: 20)",
    )
    parser.add_argument(
        "--pop-size",
        type=int,
        default=10,
        help="Population size (default: 10)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Episodes per evaluation (default: 10)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=45,
        help="Maximum samples/LLM calls (default: 45)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./experiments",
        help="Output directory (default: ./experiments)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Use mock evaluation for testing",
    )

    args = parser.parse_args()

    # Setup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine methods
    if args.method == "all":
        methods = ["funsearch", "eoh", "evoengineer"]
    else:
        methods = [args.method]

    # Determine seeds
    seeds = list(range(args.seeds))

    print("="*60)
    print("LunarLander Control Evolution Experiments")
    print("="*60)
    print(f"Methods: {methods}")
    print(f"Seeds: {seeds}")
    print(f"Generations: {args.generations}")
    print(f"Population: {args.pop_size}")
    print(f"Episodes: {args.episodes}")
    print(f"Samples: {args.samples}")
    print(f"Output: {output_dir}")
    print(f"Debug: {args.debug}")
    print("="*60)

    # Save config
    config = {
        "methods": methods,
        "seeds": seeds,
        "generations": args.generations,
        "pop_size": args.pop_size,
        "episodes": args.episodes,
        "samples": args.samples,
        "debug": args.debug,
        "timestamp": timestamp,
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # Run experiments
    results = run_all_experiments(
        methods=methods,
        seeds=seeds,
        output_dir=output_dir,
        max_generations=args.generations,
        pop_size=args.pop_size,
        num_episodes=args.episodes,
        max_samples=args.samples,
        debug=args.debug,
    )

    # Generate summary
    summary = generate_summary(results, output_dir)

    # Save all results
    with open(output_dir / "all_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print("\n" + "="*60)
    print("EXPERIMENTS COMPLETED")
    print("="*60)
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
