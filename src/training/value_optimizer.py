"""
价值函数优化模块

实现PPO算法的价值函数优化逻辑，包括MSE损失函数、价值函数clip机制和并行化更新。
支持多种价值函数训练策略和数值稳定性保证。

Author: sunsky
功能: PPO价值网络的优化和训练
TODO: 添加价值函数正则化，实现自适应学习率调整
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List, Any, Union
import logging
import numpy as np
from dataclasses import dataclass

from .training_utils import (
    clip_grad_norm,
    check_numerical_stability,
    compute_explained_variance,
    safe_mean,
    safe_std
)


@dataclass
class ValueOptimizerConfig:
    """价值优化器配置"""
    # 损失函数配置
    loss_type: str = 'mse'              # 损失类型: 'mse', 'huber', 'smooth_l1'
    huber_delta: float = 1.0            # Huber损失的delta参数
    
    # Clip配置
    use_value_clip: bool = True         # 是否使用价值函数clip
    value_clip_epsilon: float = 0.2     # 价值函数clip参数
    clip_decay: float = 1.0             # Clip参数衰减率
    min_clip_epsilon: float = 0.01      # 最小clip参数
    
    # 正则化
    l2_reg: float = 0.0                 # L2正则化系数
    value_coef: float = 0.5             # 价值损失系数
    
    # 梯度相关
    max_grad_norm: float = 0.5          # 最大梯度范数
    
    # 训练策略
    value_update_epochs: int = 1        # 价值函数更新轮数
    batch_size: Optional[int] = None    # 批量大小（None表示使用全部数据）
    
    # 数值稳定性
    eps: float = 1e-8                   # 数值稳定性常数
    value_range: Optional[Tuple[float, float]] = None  # 价值函数输出范围
    
    # 调试选项
    check_numerical_stability: bool = True
    log_detailed_stats: bool = False


class ValueLoss(nn.Module):
    """
    价值函数损失
    
    支持多种损失函数类型和价值函数clip机制。
    """
    
    def __init__(
        self,
        loss_type: str = 'mse',
        use_clip: bool = True,
        clip_epsilon: float = 0.2,
        huber_delta: float = 1.0
    ):
        """
        初始化价值损失函数
        
        Args:
            loss_type: 损失类型
            use_clip: 是否使用clip
            clip_epsilon: clip参数
            huber_delta: Huber损失参数
        """
        super().__init__()
        self.loss_type = loss_type
        self.use_clip = use_clip
        self.clip_epsilon = clip_epsilon
        self.huber_delta = huber_delta
        
        # 创建基础损失函数
        if loss_type == 'mse':
            self.base_loss_fn = nn.MSELoss(reduction='none')
        elif loss_type == 'huber':
            self.base_loss_fn = nn.HuberLoss(delta=huber_delta, reduction='none')
        elif loss_type == 'smooth_l1':
            self.base_loss_fn = nn.SmoothL1Loss(reduction='none')
        else:
            raise ValueError(f"不支持的损失类型: {loss_type}")
    
    def forward(
        self,
        values: torch.Tensor,
        targets: torch.Tensor,
        old_values: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算价值损失
        
        Args:
            values: 当前价值预测
            targets: 目标价值（回报）
            old_values: 旧的价值预测（用于clip）
            
        Returns:
            (损失值, 统计信息字典)
        """
        # 确保张量形状一致
        values = values.squeeze()
        targets = targets.squeeze()
        
        if self.use_clip and old_values is not None:
            old_values = old_values.squeeze()
            
            # 计算clip后的价值预测
            values_clipped = old_values + torch.clamp(
                values - old_values,
                -self.clip_epsilon,
                self.clip_epsilon
            )
            
            # 计算两种损失
            loss_unclipped = self.base_loss_fn(values, targets)
            loss_clipped = self.base_loss_fn(values_clipped, targets)
            
            # 取较大的损失（更保守的更新）
            loss = torch.max(loss_unclipped, loss_clipped).mean()
            
            # 统计信息
            with torch.no_grad():
                clip_fraction = (torch.abs(values - old_values) > self.clip_epsilon).float().mean()
                value_diff = torch.abs(values - old_values).mean()
        else:
            # 不使用clip的情况
            loss = self.base_loss_fn(values, targets).mean()
            clip_fraction = torch.tensor(0.0)
            value_diff = torch.tensor(0.0)
        
        # 计算统计信息
        with torch.no_grad():
            explained_var = compute_explained_variance(targets, values)
            
            stats = {
                'value_loss': loss.detach(),
                'explained_variance': torch.tensor(explained_var),
                'values_mean': values.mean(),
                'values_std': values.std(),
                'targets_mean': targets.mean(),
                'targets_std': targets.std(),
                'value_diff_mean': value_diff,
                'clip_fraction': clip_fraction
            }
        
        return loss, stats


class ValueOptimizer:
    """
    价值函数优化器
    
    实现价值函数的完整训练流程，包括多轮更新、梯度裁剪和数值稳定性检查。
    """
    
    def __init__(
        self,
        critic_model: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: ValueOptimizerConfig
    ):
        """
        初始化价值优化器
        
        Args:
            critic_model: Critic模型
            optimizer: 优化器
            config: 优化配置
        """
        self.model = critic_model
        self.optimizer = optimizer
        self.config = config
        
        # 创建损失函数
        self.value_loss = ValueLoss(
            loss_type=config.loss_type,
            use_clip=config.use_value_clip,
            clip_epsilon=config.value_clip_epsilon,
            huber_delta=config.huber_delta
        )
        
        # 统计信息
        self.optimization_stats = {
            'total_updates': 0,
            'value_loss_history': [],
            'explained_variance_history': [],
            'grad_norm_history': []
        }
        
        self.logger = logging.getLogger(__name__)
    
    def optimize_value_function(
        self,
        states: torch.Tensor,
        returns: torch.Tensor,
        old_values: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """
        优化价值函数
        
        Args:
            states: 状态批次
            returns: 目标回报
            old_values: 旧的价值预测
            
        Returns:
            优化统计信息
        """
        total_stats = {}
        
        # 数值稳定性检查
        if self.config.check_numerical_stability:
            self._check_inputs_stability(states, returns, old_values)
        
        # 多轮价值函数更新
        for epoch in range(self.config.value_update_epochs):
            # 批量处理（如果指定了批量大小）
            if self.config.batch_size is not None and len(states) > self.config.batch_size:
                epoch_stats = self._optimize_in_batches(states, returns, old_values, epoch)
            else:
                epoch_stats = self._optimize_single_batch(states, returns, old_values, epoch)
            
            # 合并统计信息
            for key, value in epoch_stats.items():
                total_stats[f'epoch_{epoch}_{key}'] = value
        
        # 更新全局统计
        self._update_global_stats(total_stats)
        
        # 衰减参数
        self._decay_parameters()
        
        return total_stats
    
    def _optimize_single_batch(
        self,
        states: torch.Tensor,
        returns: torch.Tensor,
        old_values: Optional[torch.Tensor],
        epoch: int
    ) -> Dict[str, float]:
        """优化单个批次"""
        
        # 前向传播
        values = self.model(states).squeeze()
        
        # 应用价值范围约束
        if self.config.value_range is not None:
            min_val, max_val = self.config.value_range
            values = torch.clamp(values, min_val, max_val)
        
        # 计算损失
        value_loss, loss_stats = self.value_loss(values, returns, old_values)
        
        # 添加L2正则化
        if self.config.l2_reg > 0:
            l2_loss = sum(p.pow(2.0).sum() for p in self.model.parameters())
            value_loss = value_loss + self.config.l2_reg * l2_loss
        
        # 应用价值损失系数
        total_loss = self.config.value_coef * value_loss
        
        # 反向传播
        self.optimizer.zero_grad()
        total_loss.backward()
        
        # 梯度裁剪
        grad_norm = clip_grad_norm(
            self.model.parameters(),
            self.config.max_grad_norm
        )
        
        # 更新参数
        self.optimizer.step()
        
        # 收集统计信息
        stats = {
            'value_loss': loss_stats['value_loss'].item(),
            'explained_variance': loss_stats['explained_variance'].item(),
            'values_mean': loss_stats['values_mean'].item(),
            'values_std': loss_stats['values_std'].item(),
            'targets_mean': loss_stats['targets_mean'].item(),
            'targets_std': loss_stats['targets_std'].item(),
            'grad_norm': grad_norm,
            'clip_fraction': loss_stats['clip_fraction'].item()
        }
        
        # 记录详细统计
        if self.config.log_detailed_stats:
            self._log_detailed_stats(epoch, stats)
        
        return stats
    
    def _optimize_in_batches(
        self,
        states: torch.Tensor,
        returns: torch.Tensor,
        old_values: Optional[torch.Tensor],
        epoch: int
    ) -> Dict[str, float]:
        """分批优化"""
        
        batch_size = self.config.batch_size
        total_samples = len(states)
        num_batches = (total_samples + batch_size - 1) // batch_size
        
        batch_stats = []
        
        # 随机打乱数据
        indices = torch.randperm(total_samples)
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, total_samples)
            batch_indices = indices[start_idx:end_idx]
            
            # 提取批次数据
            batch_states = states[batch_indices]
            batch_returns = returns[batch_indices]
            batch_old_values = old_values[batch_indices] if old_values is not None else None
            
            # 优化单个批次
            stats = self._optimize_single_batch(
                batch_states, batch_returns, batch_old_values, epoch
            )
            batch_stats.append(stats)
        
        # 计算平均统计信息
        avg_stats = {}
        for key in batch_stats[0].keys():
            avg_stats[key] = np.mean([stats[key] for stats in batch_stats])
        
        return avg_stats
    
    def _check_inputs_stability(
        self,
        states: torch.Tensor,
        returns: torch.Tensor,
        old_values: Optional[torch.Tensor]
    ) -> None:
        """检查输入数据的数值稳定性"""
        
        check_numerical_stability(states, "states", warn_only=True)
        check_numerical_stability(returns, "returns", warn_only=True)
        
        if old_values is not None:
            check_numerical_stability(old_values, "old_values", warn_only=True)
    
    def _log_detailed_stats(self, epoch: int, stats: Dict[str, float]) -> None:
        """记录详细统计信息"""
        self.logger.debug(f"价值优化 Epoch {epoch+1} 详细统计:")
        self.logger.debug(f"  价值损失: {stats['value_loss']:.6f}")
        self.logger.debug(f"  解释方差: {stats['explained_variance']:.6f}")
        self.logger.debug(f"  价值统计: 均值={stats['values_mean']:.4f}, "
                         f"标准差={stats['values_std']:.4f}")
        self.logger.debug(f"  目标统计: 均值={stats['targets_mean']:.4f}, "
                         f"标准差={stats['targets_std']:.4f}")
        self.logger.debug(f"  梯度范数: {stats['grad_norm']:.6f}")
        self.logger.debug(f"  裁剪比例: {stats['clip_fraction']:.4f}")
    
    def _update_global_stats(self, epoch_stats: Dict[str, float]) -> None:
        """更新全局统计信息"""
        self.optimization_stats['total_updates'] += 1
        
        # 提取最后一轮的统计信息
        last_epoch = self.config.value_update_epochs - 1
        
        if f'epoch_{last_epoch}_value_loss' in epoch_stats:
            self.optimization_stats['value_loss_history'].append(
                epoch_stats[f'epoch_{last_epoch}_value_loss']
            )
        
        if f'epoch_{last_epoch}_explained_variance' in epoch_stats:
            self.optimization_stats['explained_variance_history'].append(
                epoch_stats[f'epoch_{last_epoch}_explained_variance']
            )
        
        if f'epoch_{last_epoch}_grad_norm' in epoch_stats:
            self.optimization_stats['grad_norm_history'].append(
                epoch_stats[f'epoch_{last_epoch}_grad_norm']
            )
    
    def _decay_parameters(self) -> None:
        """衰减超参数"""
        # 衰减clip参数
        if self.config.use_value_clip:
            self.config.value_clip_epsilon = max(
                self.config.min_clip_epsilon,
                self.config.value_clip_epsilon * self.config.clip_decay
            )
            self.value_loss.clip_epsilon = self.config.value_clip_epsilon
    
    def get_optimization_stats(self) -> Dict[str, Any]:
        """获取优化统计信息"""
        stats = self.optimization_stats.copy()
        
        # 计算平均值
        if stats['value_loss_history']:
            stats['avg_value_loss'] = np.mean(stats['value_loss_history'][-100:])
            stats['recent_value_loss_trend'] = np.polyfit(
                range(len(stats['value_loss_history'][-20:])),
                stats['value_loss_history'][-20:],
                1
            )[0] if len(stats['value_loss_history']) >= 20 else 0.0
        
        if stats['explained_variance_history']:
            stats['avg_explained_variance'] = np.mean(stats['explained_variance_history'][-100:])
        
        if stats['grad_norm_history']:
            stats['avg_grad_norm'] = np.mean(stats['grad_norm_history'][-100:])
        
        # 添加当前配置
        stats['current_value_clip_epsilon'] = self.config.value_clip_epsilon
        stats['current_value_coef'] = self.config.value_coef
        
        return stats
    
    def reset_stats(self) -> None:
        """重置统计信息"""
        self.optimization_stats = {
            'total_updates': 0,
            'value_loss_history': [],
            'explained_variance_history': [],
            'grad_norm_history': []
        }
        
        self.logger.info("价值优化统计信息已重置")
    
    def save_state(self) -> Dict[str, Any]:
        """保存优化器状态"""
        return {
            'config': self.config,
            'optimization_stats': self.optimization_stats,
            'optimizer_state': self.optimizer.state_dict()
        }
    
    def load_state(self, state: Dict[str, Any]) -> None:
        """加载优化器状态"""
        self.config = state['config']
        self.optimization_stats = state['optimization_stats']
        self.optimizer.load_state_dict(state['optimizer_state'])
        
        # 更新损失函数的参数
        self.value_loss.clip_epsilon = self.config.value_clip_epsilon
        
        self.logger.info("价值优化器状态已加载")


class ParallelValueOptimizer:
    """
    并行价值优化器
    
    支持多GPU并行训练价值函数。
    """
    
    def __init__(
        self,
        critic_models: List[nn.Module],
        optimizers: List[torch.optim.Optimizer],
        config: ValueOptimizerConfig,
        devices: List[torch.device]
    ):
        """
        初始化并行价值优化器
        
        Args:
            critic_models: Critic模型列表
            optimizers: 优化器列表
            config: 优化配置
            devices: 设备列表
        """
        self.models = critic_models
        self.optimizers = optimizers
        self.config = config
        self.devices = devices
        
        # 创建单独的优化器
        self.value_optimizers = []
        for model, optimizer in zip(critic_models, optimizers):
            value_opt = ValueOptimizer(model, optimizer, config)
            self.value_optimizers.append(value_opt)
        
        self.logger = logging.getLogger(__name__)
    
    def optimize_parallel(
        self,
        states_list: List[torch.Tensor],
        returns_list: List[torch.Tensor],
        old_values_list: Optional[List[torch.Tensor]] = None
    ) -> Dict[str, float]:
        """
        并行优化价值函数
        
        Args:
            states_list: 状态批次列表
            returns_list: 回报列表
            old_values_list: 旧价值预测列表
            
        Returns:
            合并的优化统计信息
        """
        # 并行执行优化
        all_stats = []
        
        for i, (states, returns) in enumerate(zip(states_list, returns_list)):
            old_values = old_values_list[i] if old_values_list else None
            
            # 移动数据到对应设备
            states = states.to(self.devices[i])
            returns = returns.to(self.devices[i])
            if old_values is not None:
                old_values = old_values.to(self.devices[i])
            
            # 执行优化
            stats = self.value_optimizers[i].optimize_value_function(
                states, returns, old_values
            )
            all_stats.append(stats)
        
        # 合并统计信息
        merged_stats = self._merge_stats(all_stats)
        
        return merged_stats
    
    def _merge_stats(self, stats_list: List[Dict[str, float]]) -> Dict[str, float]:
        """合并多个设备的统计信息"""
        if not stats_list:
            return {}
        
        merged = {}
        
        # 对每个统计项计算平均值
        for key in stats_list[0].keys():
            values = [stats[key] for stats in stats_list if key in stats]
            if values:
                merged[key] = np.mean(values)
        
        return merged
    
    def get_combined_stats(self) -> Dict[str, Any]:
        """获取合并的统计信息"""
        all_stats = [opt.get_optimization_stats() for opt in self.value_optimizers]
        
        # 合并历史数据
        combined = {
            'total_updates': sum(stats['total_updates'] for stats in all_stats),
            'value_loss_history': [],
            'explained_variance_history': [],
            'grad_norm_history': []
        }
        
        # 合并历史列表（取平均值）
        max_len = max(len(stats['value_loss_history']) for stats in all_stats)
        
        for i in range(max_len):
            # 价值损失历史
            losses = [stats['value_loss_history'][i] for stats in all_stats 
                     if i < len(stats['value_loss_history'])]
            if losses:
                combined['value_loss_history'].append(np.mean(losses))
            
            # 解释方差历史
            variances = [stats['explained_variance_history'][i] for stats in all_stats 
                        if i < len(stats['explained_variance_history'])]
            if variances:
                combined['explained_variance_history'].append(np.mean(variances))
            
            # 梯度范数历史
            grad_norms = [stats['grad_norm_history'][i] for stats in all_stats 
                         if i < len(stats['grad_norm_history'])]
            if grad_norms:
                combined['grad_norm_history'].append(np.mean(grad_norms))
        
        return combined


if __name__ == "__main__":
    # 测试价值优化模块
    import logging
    from src.models import create_ppo_network
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # 创建测试网络
    ppo_net = create_ppo_network(
        state_dim=37,
        continuous_action_dim=5,
        discrete_action_dims=[4, 3, 3, 2],
        hidden_dims=[256, 256]
    )
    
    # 创建优化器
    optimizer = torch.optim.Adam(ppo_net.critic.parameters(), lr=1e-3)
    
    # 创建配置
    config = ValueOptimizerConfig(
        loss_type='mse',
        use_value_clip=True,
        value_clip_epsilon=0.2,
        value_update_epochs=3,
        max_grad_norm=0.5
    )
    
    # 创建价值优化器
    value_optimizer = ValueOptimizer(ppo_net.critic, optimizer, config)
    
    # 创建测试数据
    batch_size = 64
    states = torch.randn(batch_size, 37)
    returns = torch.randn(batch_size)
    old_values = torch.randn(batch_size)
    
    logger.info("测试价值函数优化...")
    
    # 执行价值优化
    optimization_stats = value_optimizer.optimize_value_function(
        states=states,
        returns=returns,
        old_values=old_values
    )
    
    logger.info("优化统计信息:")
    for key, value in optimization_stats.items():
        if isinstance(value, float):
            logger.info(f"  {key}: {value:.6f}")
    
    # 测试价值损失函数
    logger.info("\n测试价值损失函数...")
    
    value_loss = ValueLoss(
        loss_type='mse',
        use_clip=True,
        clip_epsilon=0.2
    )
    
    values = torch.randn(32)
    targets = torch.randn(32)
    old_values = torch.randn(32)
    
    loss, stats = value_loss(values, targets, old_values)
    
    logger.info(f"价值损失: {loss.item():.6f}")
    logger.info("损失统计:")
    for key, value in stats.items():
        logger.info(f"  {key}: {value.item():.6f}")
    
    # 测试不同损失类型
    logger.info("\n测试不同损失类型...")
    
    loss_types = ['mse', 'huber', 'smooth_l1']
    
    for loss_type in loss_types:
        test_loss = ValueLoss(loss_type=loss_type, use_clip=False)
        loss_val, _ = test_loss(values, targets)
        logger.info(f"{loss_type}损失: {loss_val.item():.6f}")
    
    # 获取优化器统计信息
    logger.info("\n优化器统计信息:")
    opt_stats = value_optimizer.get_optimization_stats()
    for key, value in opt_stats.items():
        if isinstance(value, (int, float)):
            logger.info(f"  {key}: {value}")
        elif isinstance(value, list) and len(value) > 0:
            logger.info(f"  {key}: 长度={len(value)}, 最新值={value[-1]:.6f}")
    
    logger.info("价值优化模块测试完成！")