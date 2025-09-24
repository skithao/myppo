"""
策略梯度更新模块

实现PPO算法的策略梯度更新逻辑，包括策略比率计算、Clip损失函数、熵正则化和多步策略更新。
支持混合动作空间和数值稳定性保证。

Author: sunsky
功能: PPO策略网络的梯度更新和优化
TODO: 添加自适应Clip参数调整，实现KL散度约束
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List, Any
import logging
import numpy as np
from dataclasses import dataclass

from .training_utils import (
    compute_gae,
    normalize_advantages,
    clip_grad_norm,
    check_numerical_stability,
    compute_policy_entropy,
    safe_mean
)


@dataclass
class PolicyUpdateConfig:
    """策略更新配置"""
    # Clip参数
    clip_epsilon: float = 0.2           # PPO clip参数ε
    clip_epsilon_decay: float = 1.0     # Clip参数衰减率
    min_clip_epsilon: float = 0.01      # 最小clip参数
    
    # 熵正则化
    entropy_coef: float = 0.01          # 熵系数
    entropy_coef_decay: float = 0.995   # 熵系数衰减率
    min_entropy_coef: float = 0.001     # 最小熵系数
    
    # 梯度相关
    max_grad_norm: float = 0.5          # 最大梯度范数
    
    # 数值稳定性
    eps: float = 1e-8                   # 数值稳定性常数
    log_prob_clamp: Tuple[float, float] = (-20.0, 2.0)  # 对数概率裁剪范围
    
    # 更新策略
    policy_update_epochs: int = 4       # 策略更新轮数
    target_kl: Optional[float] = 0.01   # 目标KL散度（早停）
    
    # 调试选项
    check_numerical_stability: bool = True
    log_detailed_stats: bool = False


class ClipLoss(nn.Module):
    """
    PPO Clip损失函数
    
    实现PPO的核心目标函数：
    L^CLIP(θ) = E[min(r_t(θ)A_t, clip(r_t(θ), 1-ε, 1+ε)A_t)]
    其中 r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)
    """
    
    def __init__(self, clip_epsilon: float = 0.2):
        super().__init__()
        self.clip_epsilon = clip_epsilon
        
    def forward(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算Clip损失
        
        Args:
            log_probs: 当前策略的对数概率
            old_log_probs: 旧策略的对数概率
            advantages: 优势函数
            
        Returns:
            (损失值, 统计信息字典)
        """
        # 计算策略比率 r_t = π_new / π_old
        ratio = torch.exp(log_probs - old_log_probs)
        
        # 计算未裁剪的目标函数
        surr1 = ratio * advantages
        
        # 计算裁剪的目标函数
        ratio_clipped = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon)
        surr2 = ratio_clipped * advantages
        
        # PPO损失：取两者的最小值（因为我们要最大化，所以取负号）
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # 统计信息
        with torch.no_grad():
            # 计算被裁剪的比例
            clipped_fraction = ((ratio < 1 - self.clip_epsilon) | 
                              (ratio > 1 + self.clip_epsilon)).float().mean()
            
            # 计算近似KL散度
            approx_kl = (old_log_probs - log_probs).mean()
            
            stats = {
                'policy_loss': policy_loss.detach(),
                'ratio_mean': ratio.mean(),
                'ratio_std': ratio.std(),
                'ratio_min': ratio.min(),
                'ratio_max': ratio.max(),
                'clipped_fraction': clipped_fraction,
                'approx_kl': approx_kl,
                'advantages_mean': advantages.mean(),
                'advantages_std': advantages.std()
            }
        
        return policy_loss, stats


class GAECalculator:
    """
    广义优势估计(GAE)计算器
    
    提供灵活的GAE计算功能，支持不同的配置和优化。
    """
    
    def __init__(
        self,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        normalize_advantages: bool = True,
        eps: float = 1e-8
    ):
        """
        初始化GAE计算器
        
        Args:
            gamma: 折扣因子
            gae_lambda: GAE参数λ
            normalize_advantages: 是否标准化优势函数
            eps: 数值稳定性常数
        """
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.normalize_advantages = normalize_advantages
        self.eps = eps
        
        self.logger = logging.getLogger(__name__)
    
    def compute_advantages_and_returns(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        next_value: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算优势函数和回报
        
        Args:
            rewards: 奖励序列 [T]
            values: 价值估计序列 [T]
            dones: 终止标志序列 [T]
            next_value: 下一个状态的价值（可选）
            
        Returns:
            (advantages, returns): 优势函数和回报
        """
        device = rewards.device
        T = len(rewards)
        
        # 构造完整的价值序列
        if next_value is not None:
            all_values = torch.cat([values, next_value.unsqueeze(0)])
        else:
            all_values = torch.cat([values, torch.zeros(1, device=device)])
        
        # 使用训练工具函数计算GAE
        advantages, returns = compute_gae(
            rewards=rewards,
            values=all_values,
            dones=dones,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            normalize=self.normalize_advantages
        )
        
        return advantages, returns
    
    def update_config(self, **kwargs):
        """更新配置参数"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
                self.logger.debug(f"更新GAE参数 {key} = {value}")


class PolicyUpdater:
    """
    策略更新器
    
    实现PPO算法的完整策略更新流程，包括多步更新、熵正则化和数值稳定性检查。
    """
    
    def __init__(
        self,
        actor_critic_model: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: PolicyUpdateConfig
    ):
        """
        初始化策略更新器
        
        Args:
            actor_critic_model: Actor-Critic模型
            optimizer: 优化器
            config: 更新配置
        """
        self.model = actor_critic_model
        self.optimizer = optimizer
        self.config = config
        
        # 创建损失函数
        self.clip_loss = ClipLoss(config.clip_epsilon)
        
        # 创建GAE计算器
        self.gae_calculator = GAECalculator(
            gamma=0.99,  # 这些参数通常从外部配置传入
            gae_lambda=0.95,
            normalize_advantages=True
        )
        
        # 统计信息
        self.update_stats = {
            'total_updates': 0,
            'policy_loss_history': [],
            'entropy_history': [],
            'kl_divergence_history': [],
            'clip_fraction_history': []
        }
        
        self.logger = logging.getLogger(__name__)
    
    def update_policy(
        self,
        states: torch.Tensor,
        actions: Dict[str, torch.Tensor],
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor
    ) -> Dict[str, float]:
        """
        执行策略更新
        
        Args:
            states: 状态批次
            actions: 动作批次
            old_log_probs: 旧策略的对数概率
            advantages: 优势函数
            returns: 回报
            
        Returns:
            更新统计信息
        """
        total_stats = {}
        early_stop = False
        
        # 多轮策略更新
        for epoch in range(self.config.policy_update_epochs):
            if early_stop:
                break
            
            # 前向传播
            values, new_log_probs, entropy = self.model.evaluate_actions(states, actions)
            
            # 数值稳定性检查
            if self.config.check_numerical_stability:
                self._check_tensors_stability(new_log_probs, old_log_probs, advantages, values)
            
            # 计算策略损失
            policy_loss, policy_stats = self.clip_loss(new_log_probs, old_log_probs, advantages)
            
            # 计算价值损失（这里简化处理，实际应该在ValueOptimizer中）
            value_loss = F.mse_loss(values.squeeze(), returns)
            
            # 计算熵损失
            entropy_loss = -self.config.entropy_coef * entropy.mean()
            
            # 总损失
            total_loss = policy_loss + value_loss + entropy_loss
            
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
            epoch_stats = {
                f'epoch_{epoch}_policy_loss': policy_stats['policy_loss'].item(),
                f'epoch_{epoch}_value_loss': value_loss.item(),
                f'epoch_{epoch}_entropy_loss': entropy_loss.item(),
                f'epoch_{epoch}_total_loss': total_loss.item(),
                f'epoch_{epoch}_grad_norm': grad_norm,
                f'epoch_{epoch}_approx_kl': policy_stats['approx_kl'].item(),
                f'epoch_{epoch}_clip_fraction': policy_stats['clipped_fraction'].item(),
                f'epoch_{epoch}_entropy': entropy.mean().item()
            }
            
            total_stats.update(epoch_stats)
            
            # 早停检查（基于KL散度）
            if (self.config.target_kl is not None and 
                policy_stats['approx_kl'].item() > self.config.target_kl):
                self.logger.info(f"KL散度超过目标值，在第{epoch+1}轮停止更新")
                early_stop = True
            
            # 记录详细统计
            if self.config.log_detailed_stats:
                self._log_detailed_stats(epoch, policy_stats, entropy, grad_norm)
        
        # 更新全局统计
        self._update_global_stats(total_stats)
        
        # 衰减参数
        self._decay_parameters()
        
        return total_stats
    
    def _check_tensors_stability(
        self,
        new_log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        values: torch.Tensor
    ) -> None:
        """检查张量数值稳定性"""
        tensors_to_check = [
            (new_log_probs, "new_log_probs"),
            (old_log_probs, "old_log_probs"),
            (advantages, "advantages"),
            (values, "values")
        ]
        
        for tensor, name in tensors_to_check:
            check_numerical_stability(
                tensor,
                name=name,
                check_finite=True,
                warn_only=True
            )
    
    def _log_detailed_stats(
        self,
        epoch: int,
        policy_stats: Dict[str, torch.Tensor],
        entropy: torch.Tensor,
        grad_norm: float
    ) -> None:
        """记录详细统计信息"""
        self.logger.debug(f"Epoch {epoch+1} 详细统计:")
        self.logger.debug(f"  策略损失: {policy_stats['policy_loss'].item():.6f}")
        self.logger.debug(f"  比率统计: 均值={policy_stats['ratio_mean'].item():.4f}, "
                         f"标准差={policy_stats['ratio_std'].item():.4f}")
        self.logger.debug(f"  裁剪比例: {policy_stats['clipped_fraction'].item():.4f}")
        self.logger.debug(f"  近似KL: {policy_stats['approx_kl'].item():.6f}")
        self.logger.debug(f"  熵: {entropy.mean().item():.6f}")
        self.logger.debug(f"  梯度范数: {grad_norm:.6f}")
    
    def _update_global_stats(self, epoch_stats: Dict[str, float]) -> None:
        """更新全局统计信息"""
        self.update_stats['total_updates'] += 1
        
        # 提取最后一轮的统计信息
        last_epoch = self.config.policy_update_epochs - 1
        
        if f'epoch_{last_epoch}_policy_loss' in epoch_stats:
            self.update_stats['policy_loss_history'].append(
                epoch_stats[f'epoch_{last_epoch}_policy_loss']
            )
        
        if f'epoch_{last_epoch}_entropy' in epoch_stats:
            self.update_stats['entropy_history'].append(
                epoch_stats[f'epoch_{last_epoch}_entropy']
            )
        
        if f'epoch_{last_epoch}_approx_kl' in epoch_stats:
            self.update_stats['kl_divergence_history'].append(
                epoch_stats[f'epoch_{last_epoch}_approx_kl']
            )
        
        if f'epoch_{last_epoch}_clip_fraction' in epoch_stats:
            self.update_stats['clip_fraction_history'].append(
                epoch_stats[f'epoch_{last_epoch}_clip_fraction']
            )
    
    def _decay_parameters(self) -> None:
        """衰减超参数"""
        # 衰减clip参数
        self.config.clip_epsilon = max(
            self.config.min_clip_epsilon,
            self.config.clip_epsilon * self.config.clip_epsilon_decay
        )
        self.clip_loss.clip_epsilon = self.config.clip_epsilon
        
        # 衰减熵系数
        self.config.entropy_coef = max(
            self.config.min_entropy_coef,
            self.config.entropy_coef * self.config.entropy_coef_decay
        )
    
    def get_update_stats(self) -> Dict[str, Any]:
        """获取更新统计信息"""
        stats = self.update_stats.copy()
        
        # 计算平均值
        if stats['policy_loss_history']:
            stats['avg_policy_loss'] = np.mean(stats['policy_loss_history'][-100:])
        
        if stats['entropy_history']:
            stats['avg_entropy'] = np.mean(stats['entropy_history'][-100:])
        
        if stats['kl_divergence_history']:
            stats['avg_kl_divergence'] = np.mean(stats['kl_divergence_history'][-100:])
        
        if stats['clip_fraction_history']:
            stats['avg_clip_fraction'] = np.mean(stats['clip_fraction_history'][-100:])
        
        # 添加当前配置
        stats['current_clip_epsilon'] = self.config.clip_epsilon
        stats['current_entropy_coef'] = self.config.entropy_coef
        
        return stats
    
    def reset_stats(self) -> None:
        """重置统计信息"""
        self.update_stats = {
            'total_updates': 0,
            'policy_loss_history': [],
            'entropy_history': [],
            'kl_divergence_history': [],
            'clip_fraction_history': []
        }
        
        self.logger.info("策略更新统计信息已重置")
    
    def save_state(self) -> Dict[str, Any]:
        """保存更新器状态"""
        return {
            'config': self.config,
            'update_stats': self.update_stats,
            'optimizer_state': self.optimizer.state_dict()
        }
    
    def load_state(self, state: Dict[str, Any]) -> None:
        """加载更新器状态"""
        self.config = state['config']
        self.update_stats = state['update_stats']
        self.optimizer.load_state_dict(state['optimizer_state'])
        
        # 更新clip损失的参数
        self.clip_loss.clip_epsilon = self.config.clip_epsilon
        
        self.logger.info("策略更新器状态已加载")


if __name__ == "__main__":
    # 测试策略更新模块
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
    optimizer = torch.optim.Adam(ppo_net.parameters(), lr=3e-4)
    
    # 创建配置
    config = PolicyUpdateConfig(
        clip_epsilon=0.2,
        entropy_coef=0.01,
        policy_update_epochs=4,
        max_grad_norm=0.5
    )
    
    # 创建策略更新器
    policy_updater = PolicyUpdater(ppo_net, optimizer, config)
    
    # 创建测试数据
    batch_size = 64
    states = torch.randn(batch_size, 37)
    actions = {
        'continuous': torch.randn(batch_size, 5),
        'discrete': torch.randint(0, 4, (batch_size, 4))
    }
    old_log_probs = torch.randn(batch_size)
    advantages = torch.randn(batch_size)
    returns = torch.randn(batch_size)
    
    logger.info("测试策略更新...")
    
    # 执行策略更新
    update_stats = policy_updater.update_policy(
        states=states,
        actions=actions,
        old_log_probs=old_log_probs,
        advantages=advantages,
        returns=returns
    )
    
    logger.info("更新统计信息:")
    for key, value in update_stats.items():
        if isinstance(value, float):
            logger.info(f"  {key}: {value:.6f}")
    
    # 测试GAE计算器
    logger.info("\n测试GAE计算器...")
    
    gae_calc = GAECalculator(gamma=0.99, gae_lambda=0.95)
    
    rewards = torch.randn(50)
    values = torch.randn(50)
    dones = torch.zeros(50, dtype=torch.bool)
    dones[24] = True  # 中间终止
    
    advantages, returns = gae_calc.compute_advantages_and_returns(
        rewards, values, dones
    )
    
    logger.info(f"GAE优势函数形状: {advantages.shape}")
    logger.info(f"GAE回报形状: {returns.shape}")
    logger.info(f"优势函数统计: 均值={advantages.mean():.4f}, 标准差={advantages.std():.4f}")
    
    # 测试Clip损失
    logger.info("\n测试Clip损失...")
    
    clip_loss = ClipLoss(clip_epsilon=0.2)
    
    new_log_probs = torch.randn(32)
    old_log_probs = torch.randn(32)
    test_advantages = torch.randn(32)
    
    loss, stats = clip_loss(new_log_probs, old_log_probs, test_advantages)
    
    logger.info(f"Clip损失: {loss.item():.6f}")
    logger.info("Clip统计:")
    for key, value in stats.items():
        logger.info(f"  {key}: {value.item():.6f}")
    
    logger.info("策略更新模块测试完成！")