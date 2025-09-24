"""
PPO算法综合评估演示

展示PPO算法的完整性能评估流程，包括所有7大类关键指标的计算、可视化和报告生成。
提供标准化的评估方法和详细的性能分析报告。

Author: sunsky
功能: PPO算法的全面性能评估演示
使用方法: python examples/comprehensive_evaluation_demo.py
"""

import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import logging
import time
import json
from pathlib import Path
from typing import Dict, List, Any

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models import create_ppo_network
from src.environment import create_student_environment
from src.training.ppo_trainer import PPOTrainer, PPOConfig
from src.evaluation import (
    MetricsCalculator,
    PPOEvaluator,
    EvaluationConfig,
    MetricsVisualizer,
    TrainingCurveVisualizer
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 配置matplotlib
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['text.usetex'] = False  # 禁用LaTeX
plt.rcParams['mathtext.default'] = 'regular'

# 尝试使用SciencePlots的IEEE格式，禁用LaTeX
try:
    import scienceplots
    plt.style.use(['science', 'no-latex'])  # 使用science样式但禁用LaTeX
except ImportError:
    try:
        plt.style.use('seaborn-v0_8')
    except:
        plt.style.use('default')


def demo_metrics_calculator():
    """演示指标计算器功能"""
    print("\n" + "="*60)
    print("1. PPO指标计算器演示")
    print("="*60)
    
    # 创建指标计算器
    calculator = MetricsCalculator(
        success_threshold=4.0,
        convergence_window=50,
        stability_window=30
    )
    
    # 启动资源监控
    calculator.start_resource_monitoring()
    
    print("模拟训练数据收集...")
    
    # 模拟100个episodes的训练数据
    for episode in range(100):
        # 模拟episode数据（逐渐改善的性能）
        base_reward = 2.0 + episode * 0.03 + np.random.normal(0, 0.5)
        episode_reward = max(0, base_reward)
        episode_length = np.random.randint(20, 60)
        episode_success = episode_reward >= calculator.success_threshold
        
        calculator.update_episode_data(episode_reward, episode_length, episode_success)
        
        # 每10个episode模拟一次训练更新
        if episode % 10 == 0:
            policy_magnitude = np.random.exponential(0.05)
            gradient_norm = np.random.lognormal(0, 0.3)
            objective_value = episode_reward + np.random.normal(0, 0.1)
            
            calculator.update_training_data(
                policy_magnitude, gradient_norm, objective_value, episode_length
            )
            
            # 模拟动作数据
            actions = {
                'continuous': torch.randn(episode_length, 5),
                'discrete': torch.randint(0, 4, (episode_length, 4))
            }
            states = torch.randn(episode_length, 37)
            
            calculator.update_action_data(actions, states)
            
            # 模拟约束检查
            calculator.update_constraint_data(
                constraint_satisfied=np.random.random() > 0.15,
                target_achieved=episode_success
            )
    
    # 计算所有指标
    print("计算所有性能指标...")
    all_metrics = calculator.calculate_all_metrics()
    
    # 输出详细报告
    print("\n=== PPO算法关键性能指标详细报告 ===")
    
    # 1. 核心性能指标
    perf = all_metrics['performance']
    print(f"\n📊 1. 核心性能指标:")
    print(f"   • 平均累积奖励: {perf.avg_cumulative_reward:.3f} ± {perf.cumulative_reward_std:.3f}")
    print(f"   • 渐进性能: {perf.asymptotic_performance:.3f}")
    print(f"   • 任务成功率: {perf.task_success_rate:.1%} ({perf.successful_episodes}/{perf.total_episodes})")
    print(f"   • 收敛Episode: {perf.convergence_episode}")
    print(f"   • 性能平台期长度: {perf.performance_plateau_length} episodes")
    
    # 2. 探索与覆盖指标
    expl = all_metrics['exploration']
    print(f"\n🔍 2. 探索与覆盖指标:")
    print(f"   • 状态覆盖率: {expl.state_coverage_rate:.1%} ({expl.visited_states:,}/{expl.total_possible_states:,})")
    print(f"   • 动作覆盖率: {expl.action_coverage_rate:.1%}")
    print(f"   • 状态访问熵: {expl.state_visitation_entropy:.2f}")
    print(f"   • 动作分布熵: {expl.action_distribution_entropy:.2f}")
    print(f"   • 动作多样性指数: {expl.action_diversity_index:.3f}")
    print(f"   • 探索效率: {expl.exploration_efficiency:.3f}")
    print(f"   • 新状态发现率: {expl.novel_state_discovery_rate:.3f}")
    
    # 3. 训练稳定性指标
    stab = all_metrics['stability']
    print(f"\n⚖️ 3. 训练稳定性指标:")
    print(f"   • 策略更新幅度: {stab.policy_update_magnitude:.6f}")
    print(f"   • 目标值波动率: {stab.objective_volatility:.3f}")
    print(f"   • 梯度范数: {stab.gradient_norm_mean:.3f} ± {stab.gradient_norm_std:.3f}")
    print(f"   • 奖励波动系数: {stab.reward_volatility_coefficient:.3f}")
    print(f"   • 奖励稳定性指数: {stab.reward_stability_index:.3f}")
    
    # 4. 效率指标
    eff = all_metrics['efficiency']
    print(f"\n⚡ 4. 效率指标:")
    print(f"   • 样本效率: {eff.sample_efficiency:.6f}")
    print(f"   • 达到阈值样本数: {eff.samples_to_threshold}")
    print(f"   • 学习曲线AUC: {eff.learning_curve_auc:.3f}")
    print(f"   • 数据重用次数: {eff.data_reuse_times:.1f}")
    print(f"   • 缓冲区利用率: {eff.buffer_utilization_rate:.1%}")
    print(f"   • 训练吞吐量: {eff.training_throughput:.1f} steps/s")
    print(f"   • Episodes/小时: {eff.episodes_per_hour:.1f}")
    
    # 5. 动作质量指标
    action = all_metrics['action_quality']
    print(f"\n🎯 5. 动作质量指标:")
    print(f"   • 动作分类准确率: {action.action_classification_accuracy:.1%}")
    print(f"   • 连续动作MSE: {action.continuous_action_mse:.6f}")
    print(f"   • 离散动作准确率: {action.discrete_action_accuracy:.1%}")
    print(f"   • 错误动作率: {action.error_action_rate:.1%} ({action.invalid_action_count}/{action.total_action_count})")
    print(f"   • 动作一致性评分: {action.action_consistency_score:.3f}")
    print(f"   • 动作平滑性指数: {action.action_smoothness_index:.3f}")
    
    # 6. 约束与目标指标
    const = all_metrics['constraint']
    print(f"\n🎯 6. 约束与目标指标:")
    print(f"   • 约束满足准确率: {const.constraint_satisfaction_accuracy:.1%}")
    print(f"   • 约束违反次数: {const.constraint_violations}/{const.total_constraints_checked}")
    print(f"   • 目标匹配准确率: {const.target_matching_accuracy:.1%}")
    print(f"   • 目标达成率: {const.target_achievement_rate:.1%}")
    print(f"   • 目标完成时间: {const.goal_completion_time:.1f} steps")
    
    # 7. 系统资源指标
    res = all_metrics['resource']
    print(f"\n💻 7. 系统资源指标:")
    print(f"   • CPU使用率: {res.cpu_usage_percent:.1f}%")
    print(f"   • 内存使用: {res.memory_usage_mb:.1f} MB")
    print(f"   • GPU使用率: {res.gpu_usage_percent:.1f}%")
    print(f"   • GPU内存使用: {res.gpu_memory_usage_mb:.1f} MB")
    print(f"   • 计算效率: {res.compute_efficiency:.3f}")
    print(f"   • 内存效率: {res.memory_efficiency:.6f}")
    print(f"   • 能耗估算: {res.energy_consumption:.3f} kWh")
    
    # 停止资源监控
    calculator.stop_resource_monitoring()
    
    return all_metrics


def demo_ppo_evaluator():
    """演示PPO评估器功能"""
    print("\n" + "="*60)
    print("2. PPO评估器演示")
    print("="*60)
    
    # 创建评估配置
    eval_config = EvaluationConfig(
        num_eval_episodes=50,
        eval_frequency=500,
        success_threshold=3.5,
        experiment_name='ppo_comprehensive_evaluation',
        save_detailed_report=True,
        generate_plots=True,
        output_dir='./evaluation_results'
    )
    
    # 创建环境和模型
    env_config = {
        'data_path': str(project_root / 'data' / 'processed' / 'student_data_22d.csv'),
        'max_episode_steps': 40
    }
    
    try:
        env = create_student_environment(**env_config)
        
        model = create_ppo_network(
            state_dim=37,
            continuous_action_dim=5,
            discrete_action_dims=[4, 3, 3, 2],
            hidden_dims=[128, 256, 128]
        )
        
        # 创建评估器
        evaluator = PPOEvaluator(eval_config, model, env, torch.device('cpu'))
        
        print("执行模型评估...")
        
        # 模拟训练统计
        training_stats = {
            'policy_loss': 0.35,
            'value_loss': 1.2,
            'entropy_loss': -0.08,
            'total_loss': 1.47,
            'grad_norm': 0.85,
            'steps_count': 200,
            'learning_rate': 3e-4
        }
        
        # 执行评估
        report = evaluator.evaluate_model(
            current_step=2000,
            training_stats=training_stats
        )
        
        print("\n=== 评估报告摘要 ===")
        print(f"实验名称: {report.experiment_name}")
        print(f"评估时间: {report.timestamp}")
        print(f"综合评分: {report.overall_score:.2f} ({report.performance_grade})")
        
        print(f"\n核心指标:")
        print(f"  • 平均累积奖励: {report.performance_metrics.avg_cumulative_reward:.3f}")
        print(f"  • 任务成功率: {report.performance_metrics.task_success_rate:.1%}")
        print(f"  • 状态覆盖率: {report.exploration_metrics.state_coverage_rate:.1%}")
        print(f"  • 训练稳定性: {report.stability_metrics.reward_volatility_coefficient:.3f}")
        print(f"  • 样本效率: {report.efficiency_metrics.sample_efficiency:.6f}")
        
        if report.strengths:
            print(f"\n主要优势:")
            for i, strength in enumerate(report.strengths[:5], 1):
                print(f"  {i}. {strength}")
        
        if report.weaknesses:
            print(f"\n待改进项:")
            for i, weakness in enumerate(report.weaknesses[:5], 1):
                print(f"  {i}. {weakness}")
        
        if report.recommendations:
            print(f"\n改进建议:")
            for i, rec in enumerate(report.recommendations[:5], 1):
                print(f"  {i}. {rec}")
        
        # 基准对比
        if report.baseline_comparison:
            print(f"\n基准对比:")
            for baseline, improvement in report.baseline_comparison.items():
                print(f"  • {baseline}: {improvement:+.2f}")
        
        # 清理资源
        evaluator.cleanup()
        
        return report
        
    except Exception as e:
        print(f"评估器演示失败: {e}")
        return None


def demo_visualization():
    """演示可视化功能"""
    print("\n" + "="*60)
    print("3. 可视化功能演示")
    print("="*60)
    
    # 创建可视化器
    visualizer = MetricsVisualizer(
        output_dir='./visualization_results',
        figsize=(15, 10),
        dpi=300
    )
    
    # 创建模拟指标数据
    from src.evaluation.metrics_calculator import (
        PerformanceMetrics, ExplorationMetrics, StabilityMetrics, 
        EfficiencyMetrics, ActionQualityMetrics, ConstraintMetrics, ResourceMetrics
    )
    
    # 模拟性能指标
    perf_metrics = PerformanceMetrics(
        avg_cumulative_reward=4.2,
        cumulative_reward_std=1.1,
        cumulative_reward_history=list(2.0 + np.cumsum(np.random.normal(0.02, 0.1, 100))),
        asymptotic_performance=4.8,
        convergence_episode=65,
        performance_plateau_length=35,
        task_success_rate=0.68,
        successful_episodes=68,
        total_episodes=100,
        success_threshold=3.5
    )
    
    # 模拟探索指标
    expl_metrics = ExplorationMetrics(
        state_coverage_rate=0.58,
        visited_states=5800,
        total_possible_states=10000,
        state_visitation_entropy=7.8,
        action_coverage_rate=0.75,
        action_distribution_entropy=2.1,
        action_diversity_index=0.68,
        exploration_efficiency=0.44,
        novel_state_discovery_rate=0.12
    )
    
    # 模拟稳定性指标
    stab_metrics = StabilityMetrics(
        policy_update_magnitude=0.08,
        policy_update_history=list(np.random.exponential(0.08, 50)),
        objective_volatility=0.15,
        objective_value_history=list(4.0 + np.random.normal(0, 0.6, 50)),
        gradient_norm_mean=0.95,
        gradient_norm_std=0.25,
        gradient_norm_history=list(np.random.lognormal(0, 0.3, 50)),
        reward_volatility_coefficient=0.26,
        reward_stability_index=0.74
    )
    
    # 模拟效率指标
    eff_metrics = EfficiencyMetrics(
        sample_efficiency=0.0035,
        samples_to_threshold=28,
        learning_curve_auc=0.72,
        data_reuse_times=4.0,
        buffer_utilization_rate=0.85,
        training_throughput=1250.0,
        steps_per_second=1250.0,
        episodes_per_hour=450.0
    )
    
    print("生成可视化图表...")
    
    # 1. 性能指标可视化
    fig1 = visualizer.plot_performance_metrics(
        perf_metrics,
        save_path=str(visualizer.output_dir / 'performance_metrics.png')
    )
    
    # 2. 探索指标可视化
    fig2 = visualizer.plot_exploration_metrics(
        expl_metrics,
        save_path=str(visualizer.output_dir / 'exploration_metrics.png')
    )
    
    # 3. 稳定性指标可视化
    fig3 = visualizer.plot_stability_metrics(
        stab_metrics,
        save_path=str(visualizer.output_dir / 'stability_metrics.png')
    )
    
    # 4. 效率指标可视化
    fig4 = visualizer.plot_efficiency_metrics(
        eff_metrics,
        save_path=str(visualizer.output_dir / 'efficiency_metrics.png')
    )
    
    print(f"可视化图表已保存到: {visualizer.output_dir}")
    
    # 显示图表
    plt.show()
    
    return visualizer


def demo_training_integration():
    """演示训练集成评估"""
    print("\n" + "="*60)
    print("4. 训练集成评估演示")
    print("="*60)
    
    # 创建简化的训练配置
    train_config = PPOConfig(
        learning_rate=3e-4,
        batch_size=32,
        n_epochs=2,
        n_steps=64,
        total_timesteps=500,  # 短期训练用于演示
        save_freq=200,
        log_freq=50,
        eval_freq=100,
        device='cpu',
        seed=42
    )
    
    # 创建环境
    env_config = {
        'data_path': str(project_root / 'data' / 'processed' / 'student_data_22d.csv'),
        'max_episode_steps': 25
    }
    
    try:
        env = create_student_environment(**env_config)
        
        # 创建模型
        model = create_ppo_network(
            state_dim=37,
            continuous_action_dim=5,
            discrete_action_dims=[4, 3, 3, 2],
            hidden_dims=[64, 128, 64]
        )
        
        # 创建训练器
        trainer = PPOTrainer(model, env, train_config)
        
        # 创建评估配置
        eval_config = EvaluationConfig(
            num_eval_episodes=20,
            eval_frequency=100,
            success_threshold=2.5,
            experiment_name='ppo_training_integration',
            output_dir='./training_evaluation_results'
        )
        
        # 创建评估器
        evaluator = PPOEvaluator(eval_config, model, env, torch.device('cpu'))
        
        print("开始集成训练和评估...")
        
        # 模拟训练过程中的评估
        evaluation_results = []
        
        for step in range(0, train_config.total_timesteps, eval_config.eval_frequency):
            if evaluator.should_evaluate(step):
                # 模拟训练统计
                training_stats = {
                    'policy_loss': max(0.1, 2.0 * np.exp(-step/200)),
                    'value_loss': max(0.5, 3.0 * np.exp(-step/150)),
                    'grad_norm': max(0.1, 2.0 * np.exp(-step/300)),
                    'steps_count': eval_config.eval_frequency
                }
                
                # 执行评估
                report = evaluator.evaluate_model(step, training_stats)
                evaluation_results.append({
                    'step': step,
                    'score': report.overall_score,
                    'grade': report.performance_grade,
                    'success_rate': report.performance_metrics.task_success_rate
                })
                
                print(f"步数 {step}: 评分 {report.overall_score:.1f} ({report.performance_grade}), "
                      f"成功率 {report.performance_metrics.task_success_rate:.1%}")
        
        # 生成训练评估摘要
        print(f"\n=== 训练评估摘要 ===")
        print(f"总评估次数: {len(evaluation_results)}")
        
        if evaluation_results:
            final_result = evaluation_results[-1]
            initial_result = evaluation_results[0]
            
            print(f"初始评分: {initial_result['score']:.1f} ({initial_result['grade']})")
            print(f"最终评分: {final_result['score']:.1f} ({final_result['grade']})")
            print(f"评分提升: {final_result['score'] - initial_result['score']:+.1f}")
            print(f"成功率提升: {final_result['success_rate'] - initial_result['success_rate']:+.1%}")
        
        # 清理资源
        evaluator.cleanup()
        
        return evaluation_results
        
    except Exception as e:
        print(f"训练集成评估失败: {e}")
        return []


def generate_comprehensive_report(all_metrics: Dict[str, Any], evaluation_report=None):
    """生成综合性能报告"""
    print("\n" + "="*60)
    print("5. 综合性能报告生成")
    print("="*60)
    
    # 创建报告目录
    report_dir = Path('./comprehensive_reports')
    report_dir.mkdir(exist_ok=True)
    
    # 生成时间戳
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    # 1. 生成JSON报告
    json_report = {
        'experiment_info': {
            'name': 'PPO综合性能评估',
            'timestamp': timestamp,
            'evaluation_method': '标准化指标计算'
        },
        'metrics': {
            'performance': {
                'avg_cumulative_reward': all_metrics['performance'].avg_cumulative_reward,
                'task_success_rate': all_metrics['performance'].task_success_rate,
                'asymptotic_performance': all_metrics['performance'].asymptotic_performance
            },
            'exploration': {
                'state_coverage_rate': all_metrics['exploration'].state_coverage_rate,
                'action_coverage_rate': all_metrics['exploration'].action_coverage_rate,
                'exploration_efficiency': all_metrics['exploration'].exploration_efficiency
            },
            'stability': {
                'policy_update_magnitude': all_metrics['stability'].policy_update_magnitude,
                'objective_volatility': all_metrics['stability'].objective_volatility,
                'reward_volatility_coefficient': all_metrics['stability'].reward_volatility_coefficient
            },
            'efficiency': {
                'sample_efficiency': all_metrics['efficiency'].sample_efficiency,
                'training_throughput': all_metrics['efficiency'].training_throughput,
                'data_reuse_times': all_metrics['efficiency'].data_reuse_times
            },
            'action_quality': {
                'action_classification_accuracy': all_metrics['action_quality'].action_classification_accuracy,
                'error_action_rate': all_metrics['action_quality'].error_action_rate
            },
            'constraint': {
                'constraint_satisfaction_accuracy': all_metrics['constraint'].constraint_satisfaction_accuracy,
                'target_matching_accuracy': all_metrics['constraint'].target_matching_accuracy
            },
            'resource': {
                'cpu_usage_percent': all_metrics['resource'].cpu_usage_percent,
                'memory_usage_mb': all_metrics['resource'].memory_usage_mb,
                'compute_efficiency': all_metrics['resource'].compute_efficiency
            }
        }
    }
    
    json_path = report_dir / f'ppo_comprehensive_report_{timestamp}.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_report, f, indent=2, ensure_ascii=False, default=str)
    
    # 2. 生成Markdown报告
    md_content = f"""# PPO算法综合性能评估报告

**评估时间**: {timestamp}  
**评估方法**: 标准化指标计算  
**数据来源**: 模拟训练数据

## 执行摘要

本报告基于PPO算法的7大类关键性能指标，对算法性能进行全面评估。评估涵盖了核心性能、探索能力、训练稳定性、效率、动作质量、约束满足和系统资源等方面。

## 1. 核心性能指标

| 指标 | 数值 | 评估 |
|------|------|------|
| 平均累积奖励 | {all_metrics['performance'].avg_cumulative_reward:.3f} ± {all_metrics['performance'].cumulative_reward_std:.3f} | {'优秀' if all_metrics['performance'].avg_cumulative_reward > 4.0 else '良好' if all_metrics['performance'].avg_cumulative_reward > 2.0 else '需改进'} |
| 渐进性能 | {all_metrics['performance'].asymptotic_performance:.3f} | {'收敛良好' if all_metrics['performance'].convergence_episode > 0 else '未收敛'} |
| 任务成功率 | {all_metrics['performance'].task_success_rate:.1%} | {'优秀' if all_metrics['performance'].task_success_rate > 0.7 else '良好' if all_metrics['performance'].task_success_rate > 0.5 else '需改进'} |

## 2. 探索与覆盖指标

| 指标 | 数值 | 评估 |
|------|------|------|
| 状态覆盖率 | {all_metrics['exploration'].state_coverage_rate:.1%} | {'充分' if all_metrics['exploration'].state_coverage_rate > 0.5 else '适中' if all_metrics['exploration'].state_coverage_rate > 0.2 else '不足'} |
| 动作覆盖率 | {all_metrics['exploration'].action_coverage_rate:.1%} | {'充分' if all_metrics['exploration'].action_coverage_rate > 0.7 else '适中' if all_metrics['exploration'].action_coverage_rate > 0.4 else '不足'} |
| 探索效率 | {all_metrics['exploration'].exploration_efficiency:.3f} | {'高效' if all_metrics['exploration'].exploration_efficiency > 0.3 else '中等' if all_metrics['exploration'].exploration_efficiency > 0.1 else '低效'} |

## 3. 训练稳定性指标

| 指标 | 数值 | 评估 |
|------|------|------|
| 策略更新幅度 | {all_metrics['stability'].policy_update_magnitude:.6f} | {'稳定' if all_metrics['stability'].policy_update_magnitude < 0.1 else '适中' if all_metrics['stability'].policy_update_magnitude < 0.2 else '不稳定'} |
| 目标值波动率 | {all_metrics['stability'].objective_volatility:.3f} | {'稳定' if all_metrics['stability'].objective_volatility < 0.2 else '适中' if all_metrics['stability'].objective_volatility < 0.4 else '不稳定'} |
| 奖励波动系数 | {all_metrics['stability'].reward_volatility_coefficient:.3f} | {'稳定' if all_metrics['stability'].reward_volatility_coefficient < 0.3 else '适中' if all_metrics['stability'].reward_volatility_coefficient < 0.5 else '不稳定'} |

## 4. 效率指标

| 指标 | 数值 | 评估 |
|------|------|------|
| 样本效率 | {all_metrics['efficiency'].sample_efficiency:.6f} | {'高效' if all_metrics['efficiency'].sample_efficiency > 0.01 else '中等' if all_metrics['efficiency'].sample_efficiency > 0.001 else '低效'} |
| 训练吞吐量 | {all_metrics['efficiency'].training_throughput:.1f} steps/s | {'高' if all_metrics['efficiency'].training_throughput > 1000 else '中' if all_metrics['efficiency'].training_throughput > 100 else '低'} |
| 数据重用次数 | {all_metrics['efficiency'].data_reuse_times:.1f} | {'充分' if all_metrics['efficiency'].data_reuse_times >= 4 else '适中' if all_metrics['efficiency'].data_reuse_times >= 2 else '不足'} |

## 5. 动作质量指标

| 指标 | 数值 | 评估 |
|------|------|------|
| 动作分类准确率 | {all_metrics['action_quality'].action_classification_accuracy:.1%} | {'优秀' if all_metrics['action_quality'].action_classification_accuracy > 0.9 else '良好' if all_metrics['action_quality'].action_classification_accuracy > 0.8 else '需改进'} |
| 错误动作率 | {all_metrics['action_quality'].error_action_rate:.1%} | {'优秀' if all_metrics['action_quality'].error_action_rate < 0.05 else '良好' if all_metrics['action_quality'].error_action_rate < 0.1 else '需改进'} |

## 6. 约束与目标指标

| 指标 | 数值 | 评估 |
|------|------|------|
| 约束满足准确率 | {all_metrics['constraint'].constraint_satisfaction_accuracy:.1%} | {'优秀' if all_metrics['constraint'].constraint_satisfaction_accuracy > 0.9 else '良好' if all_metrics['constraint'].constraint_satisfaction_accuracy > 0.8 else '需改进'} |
| 目标匹配准确率 | {all_metrics['constraint'].target_matching_accuracy:.1%} | {'优秀' if all_metrics['constraint'].target_matching_accuracy > 0.8 else '良好' if all_metrics['constraint'].target_matching_accuracy > 0.6 else '需改进'} |

## 7. 系统资源指标

| 指标 | 数值 | 评估 |
|------|------|------|
| CPU使用率 | {all_metrics['resource'].cpu_usage_percent:.1f}% | {'合理' if all_metrics['resource'].cpu_usage_percent < 80 else '偏高' if all_metrics['resource'].cpu_usage_percent < 95 else '过高'} |
| 内存使用 | {all_metrics['resource'].memory_usage_mb:.1f} MB | {'合理' if all_metrics['resource'].memory_usage_mb < 16384 else '偏高' if all_metrics['resource'].memory_usage_mb < 32768 else '过高'} |
| 计算效率 | {all_metrics['resource'].compute_efficiency:.3f} | {'高效' if all_metrics['resource'].compute_efficiency > 1.0 else '中等' if all_metrics['resource'].compute_efficiency > 0.1 else '低效'} |

## 结论与建议

基于以上指标分析，PPO算法在本次评估中表现出以下特点：

### 优势
- 任务成功率达到 {all_metrics['performance'].task_success_rate:.1%}，表现良好
- 探索能力适中，状态覆盖率为 {all_metrics['exploration'].state_coverage_rate:.1%}
- 训练过程相对稳定，奖励波动系数为 {all_metrics['stability'].reward_volatility_coefficient:.3f}

### 改进建议
1. **提升样本效率**: 当前样本效率为 {all_metrics['efficiency'].sample_efficiency:.6f}，可考虑优化网络架构
2. **增强探索能力**: 状态覆盖率仍有提升空间，建议调整探索策略
3. **优化资源使用**: 监控系统资源使用情况，确保训练效率

---
*报告生成时间: {timestamp}*
*评估工具: PPO综合评估系统 v1.0*
"""
    
    md_path = report_dir / f'ppo_comprehensive_report_{timestamp}.md'
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md_content)
    
    print(f"综合报告已生成:")
    print(f"  JSON报告: {json_path}")
    print(f"  Markdown报告: {md_path}")
    
    return json_path, md_path


def main():
    """主函数"""
    print("PPO算法综合性能评估演示")
    print("展示完整的性能指标计算、评估和可视化流程")
    
    try:
        # 1. 指标计算器演示
        all_metrics = demo_metrics_calculator()
        
        # 2. PPO评估器演示
        evaluation_report = demo_ppo_evaluator()
        
        # 3. 可视化功能演示
        visualizer = demo_visualization()
        
        # 4. 训练集成评估演示
        training_results = demo_training_integration()
        
        # 5. 生成综合报告
        json_path, md_path = generate_comprehensive_report(all_metrics, evaluation_report)
        
        print("\n" + "="*60)
        print("演示完成总结")
        print("="*60)
        print("✓ 指标计算器演示完成 - 7大类关键指标全面计算")
        print("✓ PPO评估器演示完成 - 标准化评估流程验证")
        print("✓ 可视化功能演示完成 - 多维度图表生成")
        print("✓ 训练集成评估完成 - 实时评估流程测试")
        print("✓ 综合报告生成完成 - JSON和Markdown格式")
        
        print(f"\n关键成果:")
        print(f"  📊 性能指标: 平均奖励 {all_metrics['performance'].avg_cumulative_reward:.3f}, 成功率 {all_metrics['performance'].task_success_rate:.1%}")
        print(f"  🔍 探索能力: 状态覆盖 {all_metrics['exploration'].state_coverage_rate:.1%}, 动作覆盖 {all_metrics['exploration'].action_coverage_rate:.1%}")
        print(f"  ⚖️ 训练稳定性: 奖励波动 {all_metrics['stability'].reward_volatility_coefficient:.3f}")
        print(f"  ⚡ 效率指标: 样本效率 {all_metrics['efficiency'].sample_efficiency:.6f}, 吞吐量 {all_metrics['efficiency'].training_throughput:.1f} steps/s")
        print(f"  💻 资源使用: CPU {all_metrics['resource'].cpu_usage_percent:.1f}%, 内存 {all_metrics['resource'].memory_usage_mb:.1f} MB")
        
        if evaluation_report:
            print(f"  🏆 综合评分: {evaluation_report.overall_score:.2f} ({evaluation_report.performance_grade})")
        
        print(f"\n输出文件:")
        print(f"  📈 可视化图表: ./visualization_results/")
        print(f"  📋 评估报告: ./evaluation_results/")
        print(f"  📄 综合报告: {json_path}")
        print(f"  📝 Markdown报告: {md_path}")
        
    except Exception as e:
        logger.error(f"演示过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()