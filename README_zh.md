[English](README.md) | [中文](README_zh.md)

# EvoControl: 控制策略的代码进化

本仓库包含以下论文的实验代码：

**"Code Evolution for Control: Synthesizing Policies via LLM-Driven Evolutionary Search"**

## 概述

我们系统研究了基于大语言模型 (LLM) 驱动的代码进化方法用于控制策略合成。通过在 LunarLander 基准上比较三种进化策略（FunSearch、EoH 和 EvoEngineer），我们证明了丰富的上下文反馈能够显著优于简单提示方法。

## 安装

```bash
# 克隆仓库
git clone https://github.com/pgg3/evocontrol.git
cd evocontrol

# 使用 uv 安装依赖（推荐）
uv sync

# 或使用 pip
pip install -e .
```

**PyTorch CUDA 版本说明：** 默认配置安装 CUDA 12.8 版本的 PyTorch。如果你使用其他 CUDA 版本，请编辑 `pyproject.toml` 修改索引 URL：

```toml
[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu121"  # 改为 cu118/cu121/cu124/cu128
explicit = true
```

## 配置

1. 复制环境变量模板：
```bash
cp .env.example .env
```

2. 编辑 `.env` 并添加你的 OpenAI API 密钥：
```
OPENAI_API_URL=api.openai.com
OPENAI_API_KEY=your-api-key-here
```

## 运行实验

### LLM 驱动的进化

运行 FunSearch、EoH 和 EvoEngineer 的对比实验：

```bash
# 使用 5 个随机种子运行所有方法
python run_experiments.py --method all --seeds 5

# 运行单个方法
python run_experiments.py --method evoengineer --seeds 1

# 调试模式（模拟评估）
python run_experiments.py --method evoengineer --seeds 1 --debug
```

### PPO 基线

训练 PPO 智能体作为对比：

```bash
# 使用默认设置训练（100万步，5个种子）
python train_ppo.py

# 使用自定义设置训练
python train_ppo.py --timesteps 500000 --seed 42
```

> **说明：** PPO 训练默认使用 CPU。对于 LunarLander 这类低维状态空间的简单环境，MLP 策略计算量很小，使用 CPU 比 GPU 更高效，因为避免了数据传输开销。

## 实验结果

我们的实验表明：
- **EvoEngineer** 在相同的 LLM 调用预算下，获得的奖励比 FunSearch/EoH 高 7 倍
- 扩展进化（**EvoEngineer+**）生成 59 行可解释的策略代码，成功率达到 70%
- 进化策略的成功率超过 PPO 的 60%，同时保持完全可解释性

## 引用

如果您觉得本工作对您有帮助，请引用我们的论文：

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

## 许可证

MIT License
