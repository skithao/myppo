"""
PPO算法评估模块

实现PPO算法的完整评估指标体系，包括核心性能指标、探索与覆盖指标、训练稳定性指标、
效率指标、动作质量指标、约束与目标指标以及系统资源指标。

Author: sunsky
功能: 提供PPO算法的全面性能评估和监控
TODO: 添加实时监控面板，实现自动化性能报告生成
"""

from .metrics_calculator import (
    MetricsCalculator,
    PerformanceMetrics,
    ExplorationMetrics,
    StabilityMetrics,
    EfficiencyMetrics,
    ActionQualityMetrics,
    ConstraintMetrics,
    ResourceMetrics
)

from .evaluator import (
    PPOEvaluator,
    EvaluationConfig,
    EvaluationReport
)

from .visualization import (
    MetricsVisualizer,
    TrainingCurveVisualizer,
    PerformanceAnalyzer
)

__all__ = [
    'MetricsCalculator',
    'PerformanceMetrics',
    'ExplorationMetrics', 
    'StabilityMetrics',
    'EfficiencyMetrics',
    'ActionQualityMetrics',
    'ConstraintMetrics',
    'ResourceMetrics',
    'PPOEvaluator',
    'EvaluationConfig',
    'EvaluationReport',
    'MetricsVisualizer',
    'TrainingCurveVisualizer',
    'PerformanceAnalyzer'
]

__version__ = "1.0.0"