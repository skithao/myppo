"""
PPO算法可视化模块

实现PPO算法训练过程和性能指标的全面可视化，包括训练曲线、性能分析图表、
指标对比图和交互式仪表板。支持多种图表格式和自定义样式。

Author: sunsky
功能: PPO算法的训练监控和性能可视化
TODO: 添加实时更新图表，实现交互式性能仪表板
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
import logging
from datetime import datetime
import json

from .metrics_calculator import (
    PerformanceMetrics,
    ExplorationMetrics,
    StabilityMetrics,
    EfficiencyMetrics,
    ActionQualityMetrics,
    ConstraintMetrics,
    ResourceMetrics
)
from .evaluator import EvaluationReport


# 配置matplotlib字体和样式 - 使用Times New Roman，禁用LaTeX
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['text.usetex'] = False  # 禁用LaTeX
plt.rcParams['mathtext.default'] = 'regular'  # 使用常规字体显示数学文本

# 尝试使用SciencePlots的IEEE格式，禁用LaTeX
try:
    import scienceplots
    plt.style.use(['science', 'no-latex'])  # 使用science样式但禁用LaTeX
except ImportError:
    # 如果没有安装scienceplots，使用基础配置
    plt.rcParams['axes.linewidth'] = 0.8
    plt.rcParams['grid.linewidth'] = 0.5
    plt.rcParams['lines.linewidth'] = 1.5

# 定义配色方案
COLORS = {
    'primary': '#8ECFC9',
    'secondary': '#FFBE7A', 
    'accent': '#FA7F6F',
    'success': '#82B366',
    'warning': '#FFD93D',
    'danger': '#FF6B6B',
    'info': '#4ECDC4',
    'dark': '#2C3E50',
    'light': '#F8F9FA',
    'grid': '#E0E0E0'
}


class MetricsVisualizer:
    """
    指标可视化器
    
    提供PPO算法各类指标的可视化功能。
    """
    
    def __init__(
        self,
        output_dir: str = './visualization_results',
        style: str = 'seaborn-v0_8',
        figsize: Tuple[int, int] = (12, 8),
        dpi: int = 300
    ):
        """
        初始化可视化器
        
        Args:
            output_dir: 输出目录
            style: 图表样式
            figsize: 图表大小
            dpi: 图表分辨率
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.figsize = figsize
        self.dpi = dpi
        
        # 尝试使用SciencePlots的IEEE格式，如果失败则使用基础配置
        try:
            import scienceplots
            plt.style.use(['science', 'no-latex'])  # 使用science样式但禁用LaTeX
        except ImportError:
            # 如果没有安装scienceplots，使用seaborn样式
            try:
                plt.style.use('seaborn-v0_8')
            except:
                plt.style.use('default')
        
        # 设置seaborn调色板
        sns.set_palette("husl")
        
        self.logger = logging.getLogger(__name__)
    
    def plot_performance_metrics(
        self,
        metrics: PerformanceMetrics,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        绘制核心性能指标
        
        Args:
            metrics: 性能指标
            save_path: 保存路径
            
        Returns:
            图表对象
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('PPO Core Performance Metrics', fontsize=16, fontweight='bold')
        
        # 1. 累积奖励历史
        if metrics.cumulative_reward_history:
            axes[0, 0].plot(
                metrics.cumulative_reward_history,
                color=COLORS['primary'],
                linewidth=2,
                label='累积奖励'
            )
            axes[0, 0].axhline(
                y=metrics.avg_cumulative_reward,
                color=COLORS['accent'],
                linestyle='--',
                label=f'平均值: {metrics.avg_cumulative_reward:.2f}'
            )
            axes[0, 0].fill_between(
                range(len(metrics.cumulative_reward_history)),
                metrics.avg_cumulative_reward - metrics.cumulative_reward_std,
                metrics.avg_cumulative_reward + metrics.cumulative_reward_std,
                alpha=0.2,
                color=COLORS['primary']
            )
        
        axes[0, 0].set_title('Cumulative Reward Trend', fontweight='bold')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Cumulative Reward')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # 2. Task Success Rate
        success_data = [
            metrics.task_success_rate,
            1 - metrics.task_success_rate
        ]
        success_labels = ['Success', 'Failure']
        colors = [COLORS['success'], COLORS['danger']]
        
        wedges, texts, autotexts = axes[0, 1].pie(
            success_data,
            labels=success_labels,
            colors=colors,
            autopct='%1.1f%%',
            startangle=90
        )
        axes[0, 1].set_title(f'Task Success Rate ({metrics.successful_episodes}/{metrics.total_episodes})', 
                            fontweight='bold')
        
        # 3. Asymptotic Performance Analysis
        if metrics.cumulative_reward_history and len(metrics.cumulative_reward_history) > 10:
            # 计算滑动平均
            window_size = min(10, len(metrics.cumulative_reward_history) // 4)
            moving_avg = pd.Series(metrics.cumulative_reward_history).rolling(window=window_size).mean()
            
            axes[1, 0].plot(
                metrics.cumulative_reward_history,
                color=COLORS['light'],
                alpha=0.5,
                label='Raw Data'
            )
            axes[1, 0].plot(
                moving_avg,
                color=COLORS['primary'],
                linewidth=3,
                label=f'Moving Average (window={window_size})'
            )
            
            # Mark convergence point
            if metrics.convergence_episode > 0:
                axes[1, 0].axvline(
                    x=metrics.convergence_episode,
                    color=COLORS['warning'],
                    linestyle='--',
                    label=f'Convergence: Episode {metrics.convergence_episode}'
                )
        
        axes[1, 0].set_title('Asymptotic Performance Analysis', fontweight='bold')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Reward')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
        
        # 4. Performance Statistics Summary
        axes[1, 1].axis('off')
        
        stats_text = f"""
        Performance Statistics Summary
        
        Average Cumulative Reward: {metrics.avg_cumulative_reward:.3f} ± {metrics.cumulative_reward_std:.3f}
        Asymptotic Performance: {metrics.asymptotic_performance:.3f}
        Task Success Rate: {metrics.task_success_rate:.1%}
        Convergence Episode: {metrics.convergence_episode}
        Performance Plateau Length: {metrics.performance_plateau_length} episodes
        Success Threshold: {metrics.success_threshold}
        """
        
        axes[1, 1].text(
            0.1, 0.9, stats_text,
            transform=axes[1, 1].transAxes,
            fontsize=12,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor=COLORS['light'], alpha=0.8)
        )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            self.logger.info(f"性能指标图表已保存: {save_path}")
        
        return fig
    
    def plot_exploration_metrics(
        self,
        metrics: ExplorationMetrics,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """绘制探索与覆盖指标"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('PPO探索与覆盖指标', fontsize=16, fontweight='bold')
        
        # 1. 覆盖率对比
        coverage_data = [
            metrics.state_coverage_rate,
            metrics.action_coverage_rate
        ]
        coverage_labels = ['状态覆盖率', '动作覆盖率']
        
        bars = axes[0, 0].bar(
            coverage_labels,
            coverage_data,
            color=[COLORS['primary'], COLORS['secondary']],
            alpha=0.8
        )
        
        # 添加数值标签
        for bar, value in zip(bars, coverage_data):
            height = bar.get_height()
            axes[0, 0].text(
                bar.get_x() + bar.get_width()/2.,
                height + 0.01,
                f'{value:.1%}',
                ha='center',
                va='bottom',
                fontweight='bold'
            )
        
        axes[0, 0].set_title('状态与动作覆盖率', fontweight='bold')
        axes[0, 0].set_ylabel('覆盖率')
        axes[0, 0].set_ylim(0, 1)
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        # 2. 熵值分析
        entropy_data = [
            metrics.state_visitation_entropy,
            metrics.action_distribution_entropy
        ]
        entropy_labels = ['状态访问熵', '动作分布熵']
        
        bars = axes[0, 1].bar(
            entropy_labels,
            entropy_data,
            color=[COLORS['info'], COLORS['accent']],
            alpha=0.8
        )
        
        for bar, value in zip(bars, entropy_data):
            height = bar.get_height()
            axes[0, 1].text(
                bar.get_x() + bar.get_width()/2.,
                height + max(entropy_data) * 0.02,
                f'{value:.2f}',
                ha='center',
                va='bottom',
                fontweight='bold'
            )
        
        axes[0, 1].set_title('探索熵值分析', fontweight='bold')
        axes[0, 1].set_ylabel('熵值')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # 3. 探索效率雷达图
        categories = ['状态覆盖', '动作覆盖', '多样性指数', '探索效率', '新状态发现']
        values = [
            metrics.state_coverage_rate,
            metrics.action_coverage_rate,
            metrics.action_diversity_index,
            metrics.exploration_efficiency,
            metrics.novel_state_discovery_rate
        ]
        
        # 雷达图
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        values += values[:1]  # 闭合图形
        angles += angles[:1]
        
        axes[1, 0].plot(angles, values, 'o-', linewidth=2, color=COLORS['primary'])
        axes[1, 0].fill(angles, values, alpha=0.25, color=COLORS['primary'])
        axes[1, 0].set_xticks(angles[:-1])
        axes[1, 0].set_xticklabels(categories)
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].set_title('探索能力雷达图', fontweight='bold')
        axes[1, 0].grid(True)
        
        # 4. 探索统计摘要
        axes[1, 1].axis('off')
        
        stats_text = f"""
        探索统计摘要
        
        状态覆盖率: {metrics.state_coverage_rate:.1%}
        已访问状态: {metrics.visited_states:,}
        总可能状态: {metrics.total_possible_states:,}
        
        动作覆盖率: {metrics.action_coverage_rate:.1%}
        动作多样性指数: {metrics.action_diversity_index:.3f}
        
        探索效率: {metrics.exploration_efficiency:.3f}
        新状态发现率: {metrics.novel_state_discovery_rate:.3f}
        
        状态访问熵: {metrics.state_visitation_entropy:.2f}
        动作分布熵: {metrics.action_distribution_entropy:.2f}
        """
        
        axes[1, 1].text(
            0.1, 0.9, stats_text,
            transform=axes[1, 1].transAxes,
            fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor=COLORS['light'], alpha=0.8)
        )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            self.logger.info(f"探索指标图表已保存: {save_path}")
        
        return fig
    
    def plot_stability_metrics(
        self,
        metrics: StabilityMetrics,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """绘制训练稳定性指标"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('PPO训练稳定性指标', fontsize=16, fontweight='bold')
        
        # 1. 策略更新幅度历史
        if metrics.policy_update_history:
            axes[0, 0].plot(
                metrics.policy_update_history,
                color=COLORS['primary'],
                linewidth=2,
                label='策略更新幅度'
            )
            axes[0, 0].axhline(
                y=metrics.policy_update_magnitude,
                color=COLORS['accent'],
                linestyle='--',
                label=f'平均值: {metrics.policy_update_magnitude:.6f}'
            )
        
        axes[0, 0].set_title('策略更新幅度变化', fontweight='bold')
        axes[0, 0].set_xlabel('更新次数')
        axes[0, 0].set_ylabel('更新幅度')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        axes[0, 0].set_yscale('log')  # 对数坐标
        
        # 2. 目标值波动
        if metrics.objective_value_history:
            axes[0, 1].plot(
                metrics.objective_value_history,
                color=COLORS['secondary'],
                linewidth=2,
                label='目标函数值'
            )
            
            # 计算滑动标准差
            if len(metrics.objective_value_history) > 10:
                window_std = pd.Series(metrics.objective_value_history).rolling(window=10).std()
                axes[0, 1].fill_between(
                    range(len(window_std)),
                    np.array(metrics.objective_value_history) - window_std,
                    np.array(metrics.objective_value_history) + window_std,
                    alpha=0.2,
                    color=COLORS['secondary']
                )
        
        axes[0, 1].set_title(f'目标值波动 (波动率: {metrics.objective_volatility:.3f})', fontweight='bold')
        axes[0, 1].set_xlabel('更新次数')
        axes[0, 1].set_ylabel('目标函数值')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        
        # 3. 梯度范数分布
        if metrics.gradient_norm_history:
            axes[1, 0].hist(
                metrics.gradient_norm_history,
                bins=30,
                color=COLORS['info'],
                alpha=0.7,
                edgecolor='black'
            )
            axes[1, 0].axvline(
                x=metrics.gradient_norm_mean,
                color=COLORS['accent'],
                linestyle='--',
                linewidth=2,
                label=f'均值: {metrics.gradient_norm_mean:.3f}'
            )
        
        axes[1, 0].set_title('梯度范数分布', fontweight='bold')
        axes[1, 0].set_xlabel('梯度范数')
        axes[1, 0].set_ylabel('频次')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
        
        # 4. 稳定性综合评估
        stability_scores = [
            1.0 / (1.0 + metrics.objective_volatility),  # 目标稳定性
            metrics.reward_stability_index,  # 奖励稳定性
            min(1.0, 1.0 / (metrics.gradient_norm_std + 1e-8)),  # 梯度稳定性
            min(1.0, 1.0 / (metrics.policy_update_magnitude * 1000 + 1e-8))  # 策略稳定性
        ]
        stability_labels = ['目标稳定性', '奖励稳定性', '梯度稳定性', '策略稳定性']
        
        bars = axes[1, 1].barh(
            stability_labels,
            stability_scores,
            color=[COLORS['primary'], COLORS['secondary'], COLORS['info'], COLORS['accent']],
            alpha=0.8
        )
        
        # 添加数值标签
        for bar, score in zip(bars, stability_scores):
            width = bar.get_width()
            axes[1, 1].text(
                width + 0.02,
                bar.get_y() + bar.get_height()/2,
                f'{score:.3f}',
                ha='left',
                va='center',
                fontweight='bold'
            )
        
        axes[1, 1].set_title('稳定性综合评估', fontweight='bold')
        axes[1, 1].set_xlabel('稳定性评分')
        axes[1, 1].set_xlim(0, 1.2)
        axes[1, 1].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            self.logger.info(f"稳定性指标图表已保存: {save_path}")
        
        return fig
    
    def plot_efficiency_metrics(
        self,
        metrics: EfficiencyMetrics,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """绘制效率指标"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('PPO效率指标', fontsize=16, fontweight='bold')
        
        # 1. 样本效率分析
        efficiency_data = [
            metrics.sample_efficiency * 1000,  # 放大显示
            metrics.learning_curve_auc,
            metrics.buffer_utilization_rate
        ]
        efficiency_labels = ['样本效率\n(×1000)', '学习曲线AUC', '缓冲区利用率']
        
        bars = axes[0, 0].bar(
            efficiency_labels,
            efficiency_data,
            color=[COLORS['primary'], COLORS['secondary'], COLORS['info']],
            alpha=0.8
        )
        
        for bar, value in zip(bars, efficiency_data):
            height = bar.get_height()
            axes[0, 0].text(
                bar.get_x() + bar.get_width()/2.,
                height + max(efficiency_data) * 0.02,
                f'{value:.3f}',
                ha='center',
                va='bottom',
                fontweight='bold'
            )
        
        axes[0, 0].set_title('样本效率分析', fontweight='bold')
        axes[0, 0].set_ylabel('效率值')
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        # 2. 训练吞吐量
        throughput_data = [
            metrics.training_throughput,
            metrics.steps_per_second,
            metrics.episodes_per_hour / 10  # 缩放显示
        ]
        throughput_labels = ['训练吞吐量\n(steps/s)', '步数/秒', 'Episodes/小时\n(÷10)']
        
        bars = axes[0, 1].bar(
            throughput_labels,
            throughput_data,
            color=[COLORS['accent'], COLORS['warning'], COLORS['success']],
            alpha=0.8
        )
        
        for bar, value, label in zip(bars, throughput_data, throughput_labels):
            height = bar.get_height()
            display_value = value * 10 if '÷10' in label else value
            axes[0, 1].text(
                bar.get_x() + bar.get_width()/2.,
                height + max(throughput_data) * 0.02,
                f'{display_value:.1f}',
                ha='center',
                va='bottom',
                fontweight='bold'
            )
        
        axes[0, 1].set_title('训练吞吐量', fontweight='bold')
        axes[0, 1].set_ylabel('吞吐量')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # 3. 数据重用效率
        reuse_labels = ['数据重用次数', '理论最大重用']
        reuse_values = [metrics.data_reuse_times, 10]  # 假设理论最大为10
        
        bars = axes[1, 0].bar(
            reuse_labels,
            reuse_values,
            color=[COLORS['primary'], COLORS['light']],
            alpha=0.8
        )
        
        for bar, value in zip(bars, reuse_values):
            height = bar.get_height()
            axes[1, 0].text(
                bar.get_x() + bar.get_width()/2.,
                height + 0.2,
                f'{value:.1f}',
                ha='center',
                va='bottom',
                fontweight='bold'
            )
        
        axes[1, 0].set_title('数据重用效率', fontweight='bold')
        axes[1, 0].set_ylabel('重用次数')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # 4. 效率统计摘要
        axes[1, 1].axis('off')
        
        stats_text = f"""
        效率统计摘要
        
        样本效率: {metrics.sample_efficiency:.6f}
        达到阈值样本数: {metrics.samples_to_threshold}
        学习曲线AUC: {metrics.learning_curve_auc:.3f}
        
        数据重用次数: {metrics.data_reuse_times:.1f}
        缓冲区利用率: {metrics.buffer_utilization_rate:.1%}
        
        训练吞吐量: {metrics.training_throughput:.1f} steps/s
        步数/秒: {metrics.steps_per_second:.1f}
        Episodes/小时: {metrics.episodes_per_hour:.1f}
        """
        
        axes[1, 1].text(
            0.1, 0.9, stats_text,
            transform=axes[1, 1].transAxes,
            fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor=COLORS['light'], alpha=0.8)
        )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            self.logger.info(f"效率指标图表已保存: {save_path}")
        
        return fig
    
    def plot_comprehensive_dashboard(
        self,
        report: EvaluationReport,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """绘制综合性能仪表板"""
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        fig.suptitle(f'PPO算法综合性能仪表板 - {report.experiment_name}', 
                    fontsize=18, fontweight='bold')
        
        # 1. 综合评分仪表盘
        ax1 = fig.add_subplot(gs[0, 0])
        self._plot_score_gauge(ax1, report.overall_score, report.performance_grade)
        
        # 2. 核心指标雷达图
        ax2 = fig.add_subplot(gs[0, 1:3])
        self._plot_metrics_radar(ax2, report)
        
        # 3. 资源使用情况
        ax3 = fig.add_subplot(gs[0, 3])
        self._plot_resource_usage(ax3, report.resource_metrics)
        
        # 4. 性能趋势
        ax4 = fig.add_subplot(gs[1, :2])
        if report.performance_metrics.cumulative_reward_history:
            self._plot_performance_trend(ax4, report.performance_metrics)
        
        # 5. 稳定性指标
        ax5 = fig.add_subplot(gs[1, 2:])
        self._plot_stability_summary(ax5, report.stability_metrics)
        
        # 6. 优势与建议
        ax6 = fig.add_subplot(gs[2, :])
        self._plot_analysis_summary(ax6, report)
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            self.logger.info(f"综合仪表板已保存: {save_path}")
        
        return fig
    
    def _plot_score_gauge(self, ax, score: float, grade: str):
        """绘制评分仪表盘"""
        # 创建半圆仪表盘
        theta = np.linspace(0, np.pi, 100)
        
        # 背景弧
        ax.plot(np.cos(theta), np.sin(theta), 'k-', linewidth=8, alpha=0.3)
        
        # 评分弧
        score_theta = np.linspace(0, np.pi * score / 100, int(score))
        if len(score_theta) > 0:
            ax.plot(np.cos(score_theta), np.sin(score_theta), 
                   color=COLORS['primary'], linewidth=8)
        
        # 指针
        pointer_angle = np.pi * (1 - score / 100)
        ax.arrow(0, 0, 0.8 * np.cos(pointer_angle), 0.8 * np.sin(pointer_angle),
                head_width=0.05, head_length=0.05, fc='red', ec='red')
        
        # 分数标签
        ax.text(0, -0.3, f'{score:.1f}', ha='center', va='center', 
               fontsize=24, fontweight='bold')
        ax.text(0, -0.5, grade, ha='center', va='center', 
               fontsize=18, fontweight='bold', color=COLORS['accent'])
        
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-0.7, 1.2)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title('综合评分', fontweight='bold', fontsize=14)
    
    def _plot_metrics_radar(self, ax, report: EvaluationReport):
        """绘制指标雷达图"""
        categories = ['性能', '探索', '稳定性', '效率', '动作质量', '约束满足']
        
        # 计算各类指标的归一化分数
        values = [
            min(100, report.performance_metrics.task_success_rate * 100),
            min(100, report.exploration_metrics.exploration_efficiency * 100),
            min(100, report.stability_metrics.reward_stability_index * 100),
            min(100, report.efficiency_metrics.sample_efficiency * 10000),
            min(100, report.action_quality_metrics.action_classification_accuracy * 100),
            min(100, report.constraint_metrics.constraint_satisfaction_accuracy * 100)
        ]
        
        # 雷达图
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]
        
        ax.plot(angles, values, 'o-', linewidth=3, color=COLORS['primary'], markersize=8)
        ax.fill(angles, values, alpha=0.25, color=COLORS['primary'])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=12)
        ax.set_ylim(0, 100)
        ax.set_title('核心指标雷达图', fontweight='bold', fontsize=14)
        ax.grid(True)
        
        # 添加数值标签
        for angle, value, category in zip(angles[:-1], values[:-1], categories):
            ax.text(angle, value + 5, f'{value:.1f}', 
                   ha='center', va='center', fontweight='bold', fontsize=10)
    
    def _plot_resource_usage(self, ax, metrics: ResourceMetrics):
        """绘制资源使用情况"""
        resources = ['CPU', '内存', 'GPU', 'GPU内存']
        usage = [
            metrics.cpu_usage_percent,
            min(100, metrics.memory_usage_mb / 1024 * 100),  # 假设1GB为100%
            metrics.gpu_usage_percent,
            min(100, metrics.gpu_memory_usage_mb / 1024 * 100)
        ]
        
        colors = [COLORS['primary'], COLORS['secondary'], COLORS['info'], COLORS['accent']]
        
        bars = ax.barh(resources, usage, color=colors, alpha=0.8)
        
        for bar, value in zip(bars, usage):
            width = bar.get_width()
            ax.text(width + 2, bar.get_y() + bar.get_height()/2,
                   f'{value:.1f}%', ha='left', va='center', fontweight='bold')
        
        ax.set_xlim(0, 120)
        ax.set_xlabel('使用率 (%)')
        ax.set_title('资源使用情况', fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
    
    def _plot_performance_trend(self, ax, metrics: PerformanceMetrics):
        """绘制性能趋势"""
        rewards = metrics.cumulative_reward_history
        episodes = range(len(rewards))
        
        ax.plot(episodes, rewards, color=COLORS['primary'], alpha=0.6, linewidth=1)
        
        # 滑动平均
        if len(rewards) > 10:
            window_size = max(5, len(rewards) // 20)
            moving_avg = pd.Series(rewards).rolling(window=window_size).mean()
            ax.plot(episodes, moving_avg, color=COLORS['accent'], linewidth=3, label='滑动平均')
        
        ax.axhline(y=metrics.success_threshold, color=COLORS['success'], 
                  linestyle='--', label='成功阈值')
        
        ax.set_title('性能趋势分析', fontweight='bold')
        ax.set_xlabel('Episode')
        ax.set_ylabel('累积奖励')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    def _plot_stability_summary(self, ax, metrics: StabilityMetrics):
        """绘制稳定性摘要"""
        stability_items = [
            ('策略更新', metrics.policy_update_magnitude * 1000),
            ('目标波动', metrics.objective_volatility * 100),
            ('梯度范数', metrics.gradient_norm_mean),
            ('奖励波动', metrics.reward_volatility_coefficient * 100)
        ]
        
        labels, values = zip(*stability_items)
        
        bars = ax.bar(labels, values, 
                     color=[COLORS['primary'], COLORS['secondary'], COLORS['info'], COLORS['accent']],
                     alpha=0.8)
        
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + max(values) * 0.02,
                   f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_title('稳定性指标摘要', fontweight='bold')
        ax.set_ylabel('指标值')
        ax.grid(True, alpha=0.3, axis='y')
    
    def _plot_analysis_summary(self, ax, report: EvaluationReport):
        """绘制分析摘要"""
        ax.axis('off')
        
        # 优势
        strengths_text = "✓ 主要优势:\n" + "\n".join([f"  • {s}" for s in report.strengths[:3]])
        
        # 待改进项
        weaknesses_text = "⚠ 待改进项:\n" + "\n".join([f"  • {w}" for w in report.weaknesses[:3]])
        
        # 建议
        recommendations_text = "💡 改进建议:\n" + "\n".join([f"  • {r}" for r in report.recommendations[:3]])
        
        # 基准对比
        baseline_text = ""
        if report.baseline_comparison:
            baseline_text = "📊 基准对比:\n"
            for key, value in report.baseline_comparison.items():
                baseline_text += f"  • {key}: {value:+.2f}\n"
        
        full_text = f"{strengths_text}\n\n{weaknesses_text}\n\n{recommendations_text}\n\n{baseline_text}"
        
        ax.text(0.02, 0.98, full_text, transform=ax.transAxes, fontsize=11,
               verticalalignment='top', 
               bbox=dict(boxstyle='round,pad=1', facecolor=COLORS['light'], alpha=0.8))
        
        ax.set_title('性能分析摘要', fontweight='bold', fontsize=14, pad=20)


class TrainingCurveVisualizer:
    """训练曲线可视化器"""
    
    def __init__(self, output_dir: str = './training_curves'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
    
    def plot_training_curves(
        self,
        training_history: Dict[str, List[float]],
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """绘制训练曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('PPO训练曲线', fontsize=16, fontweight='bold')
        
        # 损失曲线
        if 'policy_loss' in training_history:
            axes[0, 0].plot(training_history['policy_loss'], 
                           color=COLORS['primary'], label='策略损失')
        if 'value_loss' in training_history:
            axes[0, 0].plot(training_history['value_loss'], 
                           color=COLORS['secondary'], label='价值损失')
        
        axes[0, 0].set_title('损失函数变化')
        axes[0, 0].set_xlabel('更新步数')
        axes[0, 0].set_ylabel('损失值')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 奖励曲线
        if 'episode_reward' in training_history:
            axes[0, 1].plot(training_history['episode_reward'], 
                           color=COLORS['success'], alpha=0.6)
            # 滑动平均
            if len(training_history['episode_reward']) > 10:
                window_size = max(5, len(training_history['episode_reward']) // 20)
                moving_avg = pd.Series(training_history['episode_reward']).rolling(window=window_size).mean()
                axes[0, 1].plot(moving_avg, color=COLORS['accent'], linewidth=3)
        
        axes[0, 1].set_title('Episode奖励变化')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('奖励')
        axes[0, 1].grid(True, alpha=0.3)
        
        # KL散度和Clip比例
        if 'kl_divergence' in training_history:
            axes[1, 0].plot(training_history['kl_divergence'], 
                           color=COLORS['info'], label='KL散度')
        if 'clip_fraction' in training_history:
            axes[1, 0].plot(training_history['clip_fraction'], 
                           color=COLORS['warning'], label='Clip比例')
        
        axes[1, 0].set_title('策略更新指标')
        axes[1, 0].set_xlabel('更新步数')
        axes[1, 0].set_ylabel('指标值')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 熵值变化
        if 'entropy' in training_history:
            axes[1, 1].plot(training_history['entropy'], 
                           color=COLORS['accent'], label='策略熵')
        
        axes[1, 1].set_title('策略熵变化')
        axes[1, 1].set_xlabel('更新步数')
        axes[1, 1].set_ylabel('熵值')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"训练曲线已保存: {save_path}")
        
        return fig


class PerformanceAnalyzer:
    """性能分析器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def analyze_convergence(self, rewards: List[float], window_size: int = 100) -> Dict[str, Any]:
        """分析收敛性"""
        if len(rewards) < window_size:
            return {'converged': False, 'convergence_episode': -1}
        
        # 计算滑动平均和方差
        moving_avg = pd.Series(rewards).rolling(window=window_size).mean()
        moving_var = pd.Series(rewards).rolling(window=window_size).var()
        
        # 寻找收敛点（方差稳定且较小）
        convergence_threshold = np.std(rewards) * 0.1
        
        for i in range(window_size, len(rewards)):
            if moving_var.iloc[i] < convergence_threshold:
                return {
                    'converged': True,
                    'convergence_episode': i,
                    'convergence_value': moving_avg.iloc[i],
                    'convergence_variance': moving_var.iloc[i]
                }
        
        return {'converged': False, 'convergence_episode': -1}
    
    def detect_performance_issues(self, metrics: Dict[str, Any]) -> List[str]:
        """检测性能问题"""
        issues = []
        
        # 检查性能指标
        perf = metrics.get('performance')
        if perf and perf.task_success_rate < 0.3:
            issues.append("任务成功率过低，可能需要调整奖励函数")
        
        # 检查稳定性
        stab = metrics.get('stability')
        if stab and stab.reward_volatility_coefficient > 0.5:
            issues.append("奖励波动过大，训练不稳定")
        
        # 检查探索
        expl = metrics.get('exploration')
        if expl and expl.state_coverage_rate < 0.2:
            issues.append("状态覆盖率不足，探索能力有限")
        
        # 检查效率
        eff = metrics.get('efficiency')
        if eff and eff.sample_efficiency < 0.001:
            issues.append("样本效率低，学习速度慢")
        
        return issues


if __name__ == "__main__":
    # 测试可视化模块
    import logging
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # 创建可视化器
    visualizer = MetricsVisualizer()
    
    # 创建模拟数据
    from .metrics_calculator import (
        PerformanceMetrics, ExplorationMetrics, StabilityMetrics, EfficiencyMetrics
    )
    
    # 模拟性能指标
    perf_metrics = PerformanceMetrics(
        avg_cumulative_reward=4.5,
        cumulative_reward_std=1.2,
        cumulative_reward_history=list(np.random.normal(4.5, 1.2, 100)),
        asymptotic_performance=5.2,
        convergence_episode=60,
        performance_plateau_length=40,
        task_success_rate=0.75,
        successful_episodes=75,
        total_episodes=100,
        success_threshold=4.0
    )
    
    # 模拟探索指标
    expl_metrics = ExplorationMetrics(
        state_coverage_rate=0.65,
        visited_states=6500,
        total_possible_states=10000,
        state_visitation_entropy=8.5,
        action_coverage_rate=0.80,
        action_distribution_entropy=2.3,
        action_diversity_index=0.75,
        exploration_efficiency=0.52,
        novel_state_discovery_rate=0.15
    )
    
    logger.info("测试可视化功能...")
    
    # 测试性能指标可视化
    fig1 = visualizer.plot_performance_metrics(
        perf_metrics,
        save_path=str(visualizer.output_dir / 'test_performance_metrics.png')
    )
    
    # 测试探索指标可视化
    fig2 = visualizer.plot_exploration_metrics(
        expl_metrics,
        save_path=str(visualizer.output_dir / 'test_exploration_metrics.png')
    )
    
    logger.info("可视化测试完成！")
    logger.info(f"图表已保存到: {visualizer.output_dir}")
    
    plt.show()