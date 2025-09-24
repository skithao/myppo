"""
PPO算法训练模块

实现PPO算法的核心训练逻辑，包括经验收集、策略更新、价值函数优化和Clip机制。
支持分布式训练、数值稳定性检查和完整的日志记录。

Author: sunsky
功能: 提供PPO算法的完整训练框架
TODO: 添加多GPU训练支持，实现自适应超参数调整
"""

from .experience_buffer import (
    ExperienceBuffer,
    TrajectoryData,
    BatchSampler
)

from .ppo_trainer import (
    PPOTrainer,
    PPOConfig,
    TrainingMetrics
)

from .policy_updater import (
    PolicyUpdater,
    GAECalculator,
    ClipLoss
)

from .value_optimizer import (
    ValueOptimizer,
    ValueLoss
)

from .training_utils import (
    compute_gae,
    normalize_advantages,
    clip_grad_norm,
    check_numerical_stability
)

__all__ = [
    'ExperienceBuffer',
    'TrajectoryData', 
    'BatchSampler',
    'PPOTrainer',
    'PPOConfig',
    'TrainingMetrics',
    'PolicyUpdater',
    'GAECalculator',
    'ClipLoss',
    'ValueOptimizer',
    'ValueLoss',
    'compute_gae',
    'normalize_advantages',
    'clip_grad_norm',
    'check_numerical_stability'
]

__version__ = "1.0.0"