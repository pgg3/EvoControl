[English](README.md) | [中文](README_zh.md)

# EvoControl: Code Evolution for Control Policy Synthesis

This repository contains the experiment code for the paper:

**"Code Evolution for Control: Synthesizing Policies via LLM-Driven Evolutionary Search"**

## Overview

We present a systematic study of LLM-driven code evolution for control policy synthesis. By comparing three evolution strategies (FunSearch, EoH, and EvoEngineer) on the LunarLander benchmark, we demonstrate that rich contextual feedback dramatically outperforms minimal-prompt approaches.

## Installation

```bash
# Clone the repository
git clone https://github.com/pgg3/evocontrol.git
cd evocontrol

# Install dependencies using uv (recommended)
uv sync

# Or using pip
pip install -e .
```

**Note on PyTorch CUDA version:** The default configuration installs PyTorch with CUDA 12.8 support. If you have a different CUDA version, edit `pyproject.toml` and change the index URL:

```toml
[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu121"  # Change to cu118/cu121/cu124/cu128
explicit = true
```

## Configuration

1. Copy the environment template:
```bash
cp .env.example .env
```

2. Edit `.env` and add your OpenAI API key:
```
OPENAI_API_URL=api.openai.com
OPENAI_API_KEY=your-api-key-here
```

## Running Experiments

### LLM-Driven Evolution

Run experiments comparing FunSearch, EoH, and EvoEngineer:

```bash
# Run all methods with 5 seeds
python run_experiments.py --method all --seeds 5

# Run a single method
python run_experiments.py --method evoengineer --seeds 1

# Debug mode (mock evaluation)
python run_experiments.py --method evoengineer --seeds 1 --debug
```

### PPO Baseline

Train PPO agents for comparison:

```bash
# Train with default settings (1M timesteps, 5 seeds)
python train_ppo.py

# Train with custom settings
python train_ppo.py --timesteps 500000 --seed 42
```

> **Note:** PPO training runs on CPU by default. For simple environments like LunarLander with low-dimensional state spaces, the MLP policy has minimal computation, making CPU more efficient than GPU due to reduced data transfer overhead.

## Results

Our experiments show that:
- **EvoEngineer** achieves 7x higher reward than FunSearch/EoH with the same LLM budget
- Extended evolution (**EvoEngineer+**) produces interpretable 59-line policies with 70% success rate
- Evolved policies exceed PPO's 60% success rate while remaining fully interpretable

## Citation

If you find this work useful, please cite our paper:

```bibtex
@misc{guo2026codeevolutioncontrolsynthesizing,
      title={Code Evolution for Control: Synthesizing Policies via LLM-Driven Evolutionary Search},
      author={Ping Guo and Chao Li and Yinglan Feng and Chaoning Zhang},
      year={2026},
      eprint={2601.06845},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2601.06845},
}
```

## License

MIT License
