"""
PPO算法评估器

整合PPO算法的完整评估流程，包括指标计算、性能分析、报告生成和基准测试。
提供标准化的评估接口和详细的性能报告。

Author: sunsky
功能: PPO算法的全面性能评估和报告生成
TODO: 添加自动化评估调度，实现评估结果对比分析
"""

import torch
import numpy as np
import json
import time
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field, asdict
from pathlib import Path
import logging
from datetime import datetime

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


@dataclass
class EvaluationConfig:
    """评估配置"""
    # 评估参数
    num_eval_episodes: int = 100
    eval_frequency: int = 1000  # 每多少步评估一次
    success_threshold: float = 5.0
    convergence_window: int = 100
    
    # 指标计算参数
    stability_window: int = 50
    resource_monitor_interval: float = 1.0
    
    # 报告生成
    save_detailed_report: bool = True
    save_metrics_history: bool = True
    report_format: str = 'json'  # 'json', 'html', 'markdown'
    
    # 基准测试
    enable_benchmarking: bool = True
    benchmark_baselines: List[str] = field(default_factory=lambda: ['random', 'greedy'])
    
    # 可视化
    generate_plots: bool = True
    plot_format: str = 'png'
    
    # 输出路径
    output_dir: str = './evaluation_results'
    experiment_name: str = 'ppo_evaluation'


@dataclass
class EvaluationReport:
    """评估报告"""
    # 基本信息
    experiment_name: str
    timestamp: str
    evaluation_config: EvaluationConfig
    
    # 指标结果
    performance_metrics: PerformanceMetrics
    exploration_metrics: ExplorationMetrics
    stability_metrics: StabilityMetrics
    efficiency_metrics: EfficiencyMetrics
    action_quality_metrics: ActionQualityMetrics
    constraint_metrics: ConstraintMetrics
    resource_metrics: ResourceMetrics
    
    # 综合评分
    overall_score: float = 0.0
    performance_grade: str = 'C'
    
    # 分析结果
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    
    # 基准对比
    baseline_comparison: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    def save_to_file(self, filepath: str):
        """保存到文件"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False, default=str)


class PPOEvaluator:
    """
    PPO算法评估器
    
    提供完整的PPO算法性能评估功能，包括指标计算、性能分析和报告生成。
    """
    
    def __init__(
        self,
        config: EvaluationConfig,
        model: torch.nn.Module,
        env: Any,
        device: torch.device = torch.device('cpu')
    ):
        """
        初始化评估器
        
        Args:
            config: 评估配置
            model: PPO模型
            env: 评估环境
            device: 计算设备
        """
        self.config = config
        self.model = model
        self.env = env
        self.device = device
        
        # 创建指标计算器
        self.metrics_calculator = MetricsCalculator(
            success_threshold=config.success_threshold,
            convergence_window=config.convergence_window,
            stability_window=config.stability_window,
            resource_monitor_interval=config.resource_monitor_interval
        )
        
        # 评估历史
        self.evaluation_history = []
        self.last_evaluation_step = 0
        
        # 输出目录
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # 启动资源监控
        self.metrics_calculator.start_resource_monitoring()
        
        self.logger.info(f"PPO评估器初始化完成")
        self.logger.info(f"评估配置: {config.num_eval_episodes} episodes, 阈值 {config.success_threshold}")
    
    def should_evaluate(self, current_step: int) -> bool:
        """判断是否应该进行评估"""
        return (current_step - self.last_evaluation_step) >= self.config.eval_frequency
    
    def evaluate_model(
        self,
        current_step: int,
        training_stats: Optional[Dict[str, Any]] = None
    ) -> EvaluationReport:
        """
        评估模型性能
        
        Args:
            current_step: 当前训练步数
            training_stats: 训练统计信息
            
        Returns:
            评估报告
        """
        self.logger.info(f"开始模型评估 (步数: {current_step})")
        
        eval_start_time = time.time()
        
        # 设置模型为评估模式
        self.model.eval()
        
        # 运行评估episodes
        episode_results = self._run_evaluation_episodes()
        
        # 更新指标计算器
        self._update_metrics_from_episodes(episode_results)
        
        # 如果有训练统计信息，也更新到指标计算器
        if training_stats:
            self._update_metrics_from_training(training_stats)
        
        # 计算所有指标
        all_metrics = self.metrics_calculator.calculate_all_metrics()
        
        # 生成评估报告
        report = self._generate_evaluation_report(
            current_step, all_metrics, eval_start_time
        )
        
        # 保存报告
        if self.config.save_detailed_report:
            self._save_evaluation_report(report, current_step)
        
        # 更新评估历史
        self.evaluation_history.append({
            'step': current_step,
            'timestamp': report.timestamp,
            'overall_score': report.overall_score,
            'performance_grade': report.performance_grade
        })
        
        self.last_evaluation_step = current_step
        
        # 恢复模型训练模式
        self.model.train()
        
        eval_time = time.time() - eval_start_time
        self.logger.info(f"评估完成，耗时 {eval_time:.2f}s，总分 {report.overall_score:.2f}")
        
        return report
    
    def _run_evaluation_episodes(self) -> List[Dict[str, Any]]:
        """运行评估episodes"""
        episode_results = []
        
        for episode in range(self.config.num_eval_episodes):
            episode_result = self._run_single_episode(episode)
            episode_results.append(episode_result)
            
            if (episode + 1) % 20 == 0:
                self.logger.debug(f"评估进度: {episode + 1}/{self.config.num_eval_episodes}")
        
        return episode_results
    
    def _run_single_episode(self, episode_idx: int) -> Dict[str, Any]:
        """运行单个评估episode"""
        obs, info = self.env.reset()
        current_obs = torch.FloatTensor(obs).to(self.device)
        
        episode_reward = 0.0
        episode_length = 0
        episode_actions = []
        episode_states = []
        constraint_violations = 0
        target_achieved = False
        
        while True:
            with torch.no_grad():
                # 使用确定性策略进行评估
                action_dict, value, log_prob = self.model.get_action_and_value(
                    current_obs.unsqueeze(0), deterministic=True
                )
                
                # 提取动作
                continuous_action = action_dict['continuous'].squeeze(0).cpu().numpy()
                discrete_action = action_dict['discrete'].squeeze(0).cpu().numpy()
                
                env_action = {
                    'continuous': continuous_action,
                    'discrete': discrete_action
                }
            
            # 记录状态和动作
            episode_states.append(current_obs.cpu().numpy())
            episode_actions.append(env_action)
            
            # 执行动作
            next_obs, reward, terminated, truncated, step_info = self.env.step(env_action)
            
            episode_reward += reward
            episode_length += 1
            
            # 检查约束违反（简化检查）
            if reward < -1.0:  # 假设大负奖励表示约束违反
                constraint_violations += 1
            
            # 检查目标达成
            if reward >= self.config.success_threshold:
                target_achieved = True
            
            current_obs = torch.FloatTensor(next_obs).to(self.device)
            
            if terminated or truncated:
                break
        
        return {
            'episode_idx': episode_idx,
            'episode_reward': episode_reward,
            'episode_length': episode_length,
            'episode_success': episode_reward >= self.config.success_threshold,
            'states': episode_states,
            'actions': episode_actions,
            'constraint_violations': constraint_violations,
            'target_achieved': target_achieved
        }
    
    def _update_metrics_from_episodes(self, episode_results: List[Dict[str, Any]]):
        """从episode结果更新指标"""
        for result in episode_results:
            # 更新episode数据
            self.metrics_calculator.update_episode_data(
                episode_reward=result['episode_reward'],
                episode_length=result['episode_length'],
                episode_success=result['episode_success']
            )
            
            # 更新动作数据
            if result['actions'] and result['states']:
                # 转换动作格式
                continuous_actions = []
                discrete_actions = []
                
                for action in result['actions']:
                    continuous_actions.append(action['continuous'])
                    discrete_actions.append(action['discrete'])
                
                if continuous_actions:
                    actions_dict = {
                        'continuous': torch.FloatTensor(continuous_actions),
                        'discrete': torch.LongTensor(discrete_actions)
                    }
                    states_tensor = torch.FloatTensor(result['states'])
                    
                    self.metrics_calculator.update_action_data(actions_dict, states_tensor)
            
            # 更新约束数据
            self.metrics_calculator.update_constraint_data(
                constraint_satisfied=result['constraint_violations'] == 0,
                target_achieved=result['target_achieved']
            )
    
    def _update_metrics_from_training(self, training_stats: Dict[str, Any]):
        """从训练统计更新指标"""
        # 提取训练相关指标
        policy_magnitude = training_stats.get('policy_loss', 0.0)
        gradient_norm = training_stats.get('grad_norm', 0.0)
        objective_value = training_stats.get('total_loss', 0.0)
        steps_count = training_stats.get('steps_count', 1)
        
        self.metrics_calculator.update_training_data(
            policy_update_magnitude=policy_magnitude,
            gradient_norm=gradient_norm,
            objective_value=objective_value,
            steps_count=steps_count
        )
    
    def _generate_evaluation_report(
        self,
        current_step: int,
        all_metrics: Dict[str, Any],
        eval_start_time: float
    ) -> EvaluationReport:
        """生成评估报告"""
        
        # 计算综合评分
        overall_score = self._calculate_overall_score(all_metrics)
        performance_grade = self._get_performance_grade(overall_score)
        
        # 分析优势和劣势
        strengths, weaknesses, recommendations = self._analyze_performance(all_metrics)
        
        # 基准对比（如果启用）
        baseline_comparison = {}
        if self.config.enable_benchmarking:
            baseline_comparison = self._compare_with_baselines(all_metrics)
        
        # 创建报告
        report = EvaluationReport(
            experiment_name=self.config.experiment_name,
            timestamp=datetime.now().isoformat(),
            evaluation_config=self.config,
            performance_metrics=all_metrics['performance'],
            exploration_metrics=all_metrics['exploration'],
            stability_metrics=all_metrics['stability'],
            efficiency_metrics=all_metrics['efficiency'],
            action_quality_metrics=all_metrics['action_quality'],
            constraint_metrics=all_metrics['constraint'],
            resource_metrics=all_metrics['resource'],
            overall_score=overall_score,
            performance_grade=performance_grade,
            strengths=strengths,
            weaknesses=weaknesses,
            recommendations=recommendations,
            baseline_comparison=baseline_comparison
        )
        
        return report
    
    def _calculate_overall_score(self, all_metrics: Dict[str, Any]) -> float:
        """计算综合评分"""
        # 权重配置
        weights = {
            'performance': 0.25,
            'exploration': 0.15,
            'stability': 0.20,
            'efficiency': 0.15,
            'action_quality': 0.15,
            'constraint': 0.10
        }
        
        # 各类指标评分
        scores = {}
        
        # 性能评分
        perf = all_metrics['performance']
        perf_score = min(100, max(0, (perf.task_success_rate * 60 + 
                                    min(40, perf.avg_cumulative_reward / self.config.success_threshold * 40))))
        scores['performance'] = perf_score
        
        # 探索评分
        expl = all_metrics['exploration']
        expl_score = (expl.state_coverage_rate * 40 + 
                     expl.action_coverage_rate * 30 + 
                     expl.exploration_efficiency * 30)
        scores['exploration'] = min(100, expl_score * 100)
        
        # 稳定性评分
        stab = all_metrics['stability']
        stab_score = max(0, 100 - stab.objective_volatility * 100 - 
                        stab.reward_volatility_coefficient * 50)
        scores['stability'] = min(100, stab_score)
        
        # 效率评分
        eff = all_metrics['efficiency']
        eff_score = min(100, eff.sample_efficiency * 1000 + 
                       min(50, eff.training_throughput / 100))
        scores['efficiency'] = eff_score
        
        # 动作质量评分
        action = all_metrics['action_quality']
        action_score = (action.action_classification_accuracy * 60 + 
                       (1 - action.error_action_rate) * 40)
        scores['action_quality'] = action_score * 100
        
        # 约束评分
        const = all_metrics['constraint']
        const_score = (const.constraint_satisfaction_accuracy * 60 + 
                      const.target_matching_accuracy * 40)
        scores['constraint'] = const_score * 100
        
        # 加权平均
        overall_score = sum(scores[key] * weights[key] for key in weights.keys())
        
        return overall_score
    
    def _get_performance_grade(self, score: float) -> str:
        """获取性能等级"""
        if score >= 90:
            return 'A+'
        elif score >= 85:
            return 'A'
        elif score >= 80:
            return 'A-'
        elif score >= 75:
            return 'B+'
        elif score >= 70:
            return 'B'
        elif score >= 65:
            return 'B-'
        elif score >= 60:
            return 'C+'
        elif score >= 55:
            return 'C'
        elif score >= 50:
            return 'C-'
        else:
            return 'D'
    
    def _analyze_performance(self, all_metrics: Dict[str, Any]) -> Tuple[List[str], List[str], List[str]]:
        """分析性能优势和劣势"""
        strengths = []
        weaknesses = []
        recommendations = []
        
        # 性能分析
        perf = all_metrics['performance']
        if perf.task_success_rate > 0.8:
            strengths.append(f"高任务成功率 ({perf.task_success_rate:.1%})")
        elif perf.task_success_rate < 0.3:
            weaknesses.append(f"低任务成功率 ({perf.task_success_rate:.1%})")
            recommendations.append("考虑调整奖励函数或增加训练时间")
        
        # 探索分析
        expl = all_metrics['exploration']
        if expl.state_coverage_rate > 0.7:
            strengths.append(f"良好的状态覆盖率 ({expl.state_coverage_rate:.1%})")
        elif expl.state_coverage_rate < 0.3:
            weaknesses.append(f"状态覆盖率不足 ({expl.state_coverage_rate:.1%})")
            recommendations.append("增加探索策略或调整熵系数")
        
        # 稳定性分析
        stab = all_metrics['stability']
        if stab.reward_volatility_coefficient < 0.2:
            strengths.append("训练过程稳定，奖励波动小")
        elif stab.reward_volatility_coefficient > 0.5:
            weaknesses.append("训练不稳定，奖励波动大")
            recommendations.append("减小学习率或增加批量大小")
        
        # 效率分析
        eff = all_metrics['efficiency']
        if eff.sample_efficiency > 0.01:
            strengths.append("样本效率较高")
        elif eff.sample_efficiency < 0.001:
            weaknesses.append("样本效率低")
            recommendations.append("优化网络架构或调整超参数")
        
        # 资源分析
        res = all_metrics['resource']
        if res.cpu_usage_percent < 80:
            strengths.append("CPU资源使用合理")
        elif res.cpu_usage_percent > 95:
            weaknesses.append("CPU使用率过高")
            recommendations.append("考虑减少并行度或优化计算")
        
        return strengths, weaknesses, recommendations
    
    def _compare_with_baselines(self, all_metrics: Dict[str, Any]) -> Dict[str, float]:
        """与基准方法对比"""
        baseline_comparison = {}
        
        # 简化的基准对比
        current_performance = all_metrics['performance'].avg_cumulative_reward
        
        # 随机策略基准
        random_baseline = 0.0  # 假设随机策略平均奖励为0
        baseline_comparison['random_improvement'] = current_performance - random_baseline
        
        # 贪婪策略基准
        greedy_baseline = self.config.success_threshold * 0.6  # 假设贪婪策略能达到60%成功率
        baseline_comparison['greedy_improvement'] = current_performance - greedy_baseline
        
        return baseline_comparison
    
    def _save_evaluation_report(self, report: EvaluationReport, current_step: int):
        """保存评估报告"""
        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.config.experiment_name}_eval_step_{current_step}_{timestamp}"
        
        # 保存JSON报告
        json_path = self.output_dir / f"{filename}.json"
        report.save_to_file(str(json_path))
        
        # 保存Markdown报告（如果配置）
        if self.config.report_format == 'markdown':
            md_path = self.output_dir / f"{filename}.md"
            self._save_markdown_report(report, str(md_path))
        
        self.logger.info(f"评估报告已保存: {json_path}")
    
    def _save_markdown_report(self, report: EvaluationReport, filepath: str):
        """保存Markdown格式报告"""
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"# PPO算法性能评估报告\n\n")
            f.write(f"**实验名称**: {report.experiment_name}\n")
            f.write(f"**评估时间**: {report.timestamp}\n")
            f.write(f"**综合评分**: {report.overall_score:.2f} ({report.performance_grade})\n\n")
            
            # 核心性能指标
            f.write("## 1. 核心性能指标\n\n")
            perf = report.performance_metrics
            f.write(f"- **平均累积奖励**: {perf.avg_cumulative_reward:.3f} ± {perf.cumulative_reward_std:.3f}\n")
            f.write(f"- **渐进性能**: {perf.asymptotic_performance:.3f}\n")
            f.write(f"- **任务成功率**: {perf.task_success_rate:.1%}\n\n")
            
            # 探索与覆盖指标
            f.write("## 2. 探索与覆盖指标\n\n")
            expl = report.exploration_metrics
            f.write(f"- **状态覆盖率**: {expl.state_coverage_rate:.1%}\n")
            f.write(f"- **动作覆盖率**: {expl.action_coverage_rate:.1%}\n")
            f.write(f"- **探索效率**: {expl.exploration_efficiency:.3f}\n\n")
            
            # 训练稳定性指标
            f.write("## 3. 训练稳定性指标\n\n")
            stab = report.stability_metrics
            f.write(f"- **策略更新幅度**: {stab.policy_update_magnitude:.6f}\n")
            f.write(f"- **目标值波动率**: {stab.objective_volatility:.3f}\n")
            f.write(f"- **梯度范数**: {stab.gradient_norm_mean:.3f} ± {stab.gradient_norm_std:.3f}\n")
            f.write(f"- **奖励波动系数**: {stab.reward_volatility_coefficient:.3f}\n\n")
            
            # 效率指标
            f.write("## 4. 效率指标\n\n")
            eff = report.efficiency_metrics
            f.write(f"- **样本效率**: {eff.sample_efficiency:.6f}\n")
            f.write(f"- **数据重用次数**: {eff.data_reuse_times:.1f}\n")
            f.write(f"- **训练吞吐量**: {eff.training_throughput:.1f} steps/s\n\n")
            
            # 优势和建议
            if report.strengths:
                f.write("## 优势\n\n")
                for strength in report.strengths:
                    f.write(f"- {strength}\n")
                f.write("\n")
            
            if report.weaknesses:
                f.write("## 待改进项\n\n")
                for weakness in report.weaknesses:
                    f.write(f"- {weakness}\n")
                f.write("\n")
            
            if report.recommendations:
                f.write("## 改进建议\n\n")
                for rec in report.recommendations:
                    f.write(f"- {rec}\n")
                f.write("\n")
    
    def get_evaluation_summary(self) -> Dict[str, Any]:
        """获取评估摘要"""
        if not self.evaluation_history:
            return {}
        
        latest = self.evaluation_history[-1]
        
        summary = {
            'total_evaluations': len(self.evaluation_history),
            'latest_step': latest['step'],
            'latest_score': latest['overall_score'],
            'latest_grade': latest['performance_grade'],
            'score_trend': 'improving' if len(self.evaluation_history) > 1 and 
                          latest['overall_score'] > self.evaluation_history[-2]['overall_score'] else 'stable'
        }
        
        return summary
    
    def cleanup(self):
        """清理资源"""
        self.metrics_calculator.stop_resource_monitoring()
        self.logger.info("PPO评估器已清理")


if __name__ == "__main__":
    # 测试PPO评估器
    import logging
    from src.models import create_ppo_network
    from src.environment import create_student_environment
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # 创建评估配置
    config = EvaluationConfig(
        num_eval_episodes=20,  # 减少episode数量用于测试
        eval_frequency=100,
        success_threshold=3.0,
        experiment_name='ppo_test_evaluation'
    )
    
    # 创建环境和模型
    env_config = {
        'data_path': 's:/xxq/PPO/myppo/data/processed/student_data_22d.csv',
        'max_episode_steps': 30
    }
    
    try:
        env = create_student_environment(**env_config)
        
        model = create_ppo_network(
            state_dim=37,
            continuous_action_dim=5,
            discrete_action_dims=[4, 3, 3, 2],
            hidden_dims=[64, 128, 64]
        )
        
        # 创建评估器
        evaluator = PPOEvaluator(config, model, env, torch.device('cpu'))
        
        logger.info("开始PPO评估器测试...")
        
        # 模拟训练统计
        training_stats = {
            'policy_loss': 0.5,
            'grad_norm': 1.2,
            'total_loss': 2.1,
            'steps_count': 100
        }
        
        # 执行评估
        report = evaluator.evaluate_model(
            current_step=1000,
            training_stats=training_stats
        )
        
        logger.info("=== 评估报告摘要 ===")
        logger.info(f"综合评分: {report.overall_score:.2f} ({report.performance_grade})")
        logger.info(f"任务成功率: {report.performance_metrics.task_success_rate:.1%}")
        logger.info(f"平均奖励: {report.performance_metrics.avg_cumulative_reward:.3f}")
        logger.info(f"状态覆盖率: {report.exploration_metrics.state_coverage_rate:.1%}")
        logger.info(f"训练稳定性: {report.stability_metrics.reward_volatility_coefficient:.3f}")
        
        if report.strengths:
            logger.info("主要优势:")
            for strength in report.strengths[:3]:
                logger.info(f"  - {strength}")
        
        if report.recommendations:
            logger.info("改进建议:")
            for rec in report.recommendations[:3]:
                logger.info(f"  - {rec}")
        
        # 获取评估摘要
        summary = evaluator.get_evaluation_summary()
        logger.info(f"评估摘要: {summary}")
        
        # 清理资源
        evaluator.cleanup()
        
        logger.info("PPO评估器测试完成！")
        
    except Exception as e:
        logger.error(f"评估器测试失败: {e}")
        import traceback
        traceback.print_exc()