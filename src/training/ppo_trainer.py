"""
PPO训练器主模块

整合PPO算法的所有训练组件，实现完整的训练流程。包括经验收集、策略更新、价值函数优化、
Clip机制和分布式训练支持。提供完整的训练监控和日志记录功能。

Author: sunsky
功能: PPO算法的完整训练框架和流程控制
TODO: 添加自动超参数调优，实现训练检查点恢复
"""

import torch
import torch.nn as nn
import torch.distributed as dist
from typing import Dict, List, Tuple, Optional, Any, Union, Callable
import logging
import numpy as np
import time
import os
from dataclasses import dataclass, field
from pathlib import Path
import json

from .experience_buffer import ExperienceBuffer, TrajectoryData, BatchSampler
from .policy_updater import PolicyUpdater, PolicyUpdateConfig
from .value_optimizer import ValueOptimizer, ValueOptimizerConfig
from .training_utils import (
    compute_gae,
    normalize_advantages,
    set_seed,
    get_device_info,
    check_numerical_stability,
    log_tensor_stats
)


@dataclass
class PPOConfig:
    """PPO训练配置"""
    # 基础训练参数
    learning_rate: float = 3e-4             # 学习率
    batch_size: int = 64                    # 批量大小
    n_epochs: int = 4                       # 每次更新的轮数
    n_steps: int = 2048                     # 每次收集的步数
    
    # PPO特定参数
    clip_epsilon: float = 0.2               # PPO clip参数
    entropy_coef: float = 0.01              # 熵系数
    value_coef: float = 0.5                 # 价值损失系数
    max_grad_norm: float = 0.5              # 最大梯度范数
    
    # GAE参数
    gamma: float = 0.99                     # 折扣因子
    gae_lambda: float = 0.95                # GAE参数λ
    
    # 训练控制
    total_timesteps: int = 1000000          # 总训练步数
    save_freq: int = 10000                  # 保存频率
    log_freq: int = 1000                    # 日志频率
    eval_freq: int = 5000                   # 评估频率
    
    # 数值稳定性
    normalize_advantages: bool = True        # 是否标准化优势函数
    clip_value_loss: bool = True            # 是否clip价值损失
    
    # 设备和并行
    device: str = 'auto'                    # 设备选择
    num_envs: int = 1                       # 并行环境数量
    
    # 随机种子
    seed: Optional[int] = None              # 随机种子
    
    # 保存路径
    save_dir: str = './checkpoints'         # 模型保存目录
    log_dir: str = './logs'                 # 日志保存目录
    
    # 调试选项
    debug_mode: bool = False                # 调试模式
    check_numerical_stability: bool = True   # 数值稳定性检查
    
    def __post_init__(self):
        """后处理初始化"""
        # 自动设备选择
        if self.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 创建保存目录
        Path(self.save_dir).mkdir(parents=True, exist_ok=True)
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)


@dataclass
class TrainingMetrics:
    """训练指标"""
    # 基础指标
    timestep: int = 0
    episode: int = 0
    total_reward: float = 0.0
    episode_length: float = 0.0
    
    # 损失指标
    policy_loss: float = 0.0
    value_loss: float = 0.0
    entropy_loss: float = 0.0
    total_loss: float = 0.0
    
    # PPO特定指标
    clip_fraction: float = 0.0
    approx_kl: float = 0.0
    explained_variance: float = 0.0
    
    # 性能指标
    fps: float = 0.0
    learning_rate: float = 0.0
    grad_norm: float = 0.0
    
    # 时间指标
    time_elapsed: float = 0.0
    collection_time: float = 0.0
    update_time: float = 0.0
    
    def to_dict(self) -> Dict[str, float]:
        """转换为字典"""
        return {
            'timestep': self.timestep,
            'episode': self.episode,
            'total_reward': self.total_reward,
            'episode_length': self.episode_length,
            'policy_loss': self.policy_loss,
            'value_loss': self.value_loss,
            'entropy_loss': self.entropy_loss,
            'total_loss': self.total_loss,
            'clip_fraction': self.clip_fraction,
            'approx_kl': self.approx_kl,
            'explained_variance': self.explained_variance,
            'fps': self.fps,
            'learning_rate': self.learning_rate,
            'grad_norm': self.grad_norm,
            'time_elapsed': self.time_elapsed,
            'collection_time': self.collection_time,
            'update_time': self.update_time
        }


class PPOTrainer:
    """
    PPO训练器
    
    整合所有PPO训练组件，提供完整的训练流程控制和监控。
    """
    
    def __init__(
        self,
        model: nn.Module,
        env: Any,  # 环境接口
        config: PPOConfig,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
    ):
        """
        初始化PPO训练器
        
        Args:
            model: PPO模型（Actor-Critic）
            env: 训练环境
            config: 训练配置
            optimizer: 优化器（可选）
            lr_scheduler: 学习率调度器（可选）
        """
        self.config = config
        self.env = env
        self.device = torch.device(config.device)
        
        # 设置随机种子
        if config.seed is not None:
            set_seed(config.seed)
        
        # 模型设置
        self.model = model.to(self.device)
        
        # 优化器设置
        if optimizer is None:
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=config.learning_rate,
                eps=1e-5
            )
        else:
            self.optimizer = optimizer
        
        self.lr_scheduler = lr_scheduler
        
        # 创建训练组件
        self._setup_training_components()
        
        # 创建经验缓冲区
        self.experience_buffer = ExperienceBuffer(
            capacity=config.n_steps * 2,  # 双倍容量以防溢出
            device=self.device
        )
        
        # 训练状态
        self.current_timestep = 0
        self.current_episode = 0
        self.start_time = time.time()
        
        # 统计信息
        self.training_stats = {
            'episode_rewards': [],
            'episode_lengths': [],
            'policy_losses': [],
            'value_losses': [],
            'entropy_losses': [],
            'clip_fractions': [],
            'kl_divergences': [],
            'explained_variances': []
        }
        
        # 日志设置
        self.logger = logging.getLogger(__name__)
        self._setup_logging()
        
        self.logger.info(f"PPO训练器初始化完成")
        self.logger.info(f"设备: {self.device}")
        self.logger.info(f"模型参数数量: {sum(p.numel() for p in self.model.parameters()):,}")
        
        # 记录设备信息
        device_info = get_device_info()
        for key, value in device_info.items():
            self.logger.info(f"{key}: {value}")
    
    def _setup_training_components(self):
        """设置训练组件"""
        # 策略更新器配置
        policy_config = PolicyUpdateConfig(
            clip_epsilon=self.config.clip_epsilon,
            entropy_coef=self.config.entropy_coef,
            max_grad_norm=self.config.max_grad_norm,
            policy_update_epochs=self.config.n_epochs,
            check_numerical_stability=self.config.check_numerical_stability
        )
        
        # 价值优化器配置
        value_config = ValueOptimizerConfig(
            use_value_clip=self.config.clip_value_loss,
            value_coef=self.config.value_coef,
            max_grad_norm=self.config.max_grad_norm,
            value_update_epochs=1,  # 通常价值函数更新1轮
            check_numerical_stability=self.config.check_numerical_stability
        )
        
        # 创建更新器
        self.policy_updater = PolicyUpdater(
            self.model, self.optimizer, policy_config
        )
        
        self.value_optimizer = ValueOptimizer(
            self.model.critic, self.optimizer, value_config
        )
    
    def _setup_logging(self):
        """设置日志"""
        # 创建文件处理器
        log_file = Path(self.config.log_dir) / 'training.log'
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        
        # 创建格式器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        
        # 添加处理器
        self.logger.addHandler(file_handler)
    
    def collect_experience(self, n_steps: int) -> TrajectoryData:
        """
        收集经验数据
        
        Args:
            n_steps: 收集步数
            
        Returns:
            收集的轨迹数据
        """
        collection_start = time.time()
        
        # 存储收集的数据
        states = []
        actions = {'continuous': [], 'discrete': []}
        rewards = []
        values = []
        log_probs = []
        dones = []
        
        # 重置环境
        obs, info = self.env.reset()
        current_obs = torch.FloatTensor(obs).to(self.device)
        
        episode_reward = 0.0
        episode_length = 0
        
        for step in range(n_steps):
            # 获取动作和价值
            with torch.no_grad():
                action_dict, value, log_prob = self.model.get_action_and_value(
                    current_obs.unsqueeze(0)
                )
                
                # 提取动作
                continuous_action = action_dict['continuous'].squeeze(0).cpu().numpy()
                discrete_action = action_dict['discrete'].squeeze(0).cpu().numpy()
                
                # 组合动作（根据环境接口调整）
                env_action = {
                    'continuous': continuous_action,
                    'discrete': discrete_action
                }
            
            # 执行动作
            next_obs, reward, terminated, truncated, step_info = self.env.step(env_action)
            done = terminated or truncated
            
            # 存储数据
            states.append(current_obs.cpu())
            actions['continuous'].append(torch.FloatTensor(continuous_action))
            actions['discrete'].append(torch.LongTensor(discrete_action))
            rewards.append(reward)
            values.append(value.squeeze().cpu())
            log_probs.append(log_prob.cpu())
            dones.append(done)
            
            # 更新状态
            current_obs = torch.FloatTensor(next_obs).to(self.device)
            episode_reward += reward
            episode_length += 1
            self.current_timestep += 1
            
            # 处理episode结束
            if done:
                self.training_stats['episode_rewards'].append(episode_reward)
                self.training_stats['episode_lengths'].append(episode_length)
                self.current_episode += 1
                
                # 重置环境
                obs, info = self.env.reset()
                current_obs = torch.FloatTensor(obs).to(self.device)
                episode_reward = 0.0
                episode_length = 0
        
        # 获取最后状态的价值（用于GAE计算）
        with torch.no_grad():
            next_value = self.model.get_value(current_obs.unsqueeze(0)).squeeze().cpu()
        
        # 转换为张量
        states_tensor = torch.stack(states)
        actions_tensor = {
            'continuous': torch.stack(actions['continuous']),
            'discrete': torch.stack(actions['discrete'])
        }
        rewards_tensor = torch.FloatTensor(rewards)
        values_tensor = torch.stack(values)
        log_probs_tensor = torch.stack(log_probs)
        dones_tensor = torch.BoolTensor(dones)
        
        # 计算GAE
        all_values = torch.cat([values_tensor, next_value.unsqueeze(0)])
        advantages, returns = compute_gae(
            rewards_tensor,
            all_values,
            dones_tensor,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            normalize=self.config.normalize_advantages
        )
        
        # 创建轨迹数据
        trajectory = TrajectoryData(
            states=states_tensor,
            actions=actions_tensor,
            rewards=rewards_tensor,
            values=values_tensor,
            log_probs=log_probs_tensor,
            dones=dones_tensor,
            advantages=advantages,
            returns=returns,
            episode_id=self.current_episode,
            trajectory_length=n_steps,
            total_reward=float(rewards_tensor.sum())
        )
        
        collection_time = time.time() - collection_start
        
        self.logger.debug(f"经验收集完成: {n_steps}步, 耗时{collection_time:.2f}s")
        
        return trajectory
    
    def update_model(self, trajectory: TrajectoryData) -> Dict[str, float]:
        """
        更新模型
        
        Args:
            trajectory: 轨迹数据
            
        Returns:
            更新统计信息
        """
        update_start = time.time()
        
        # 移动数据到设备
        trajectory = trajectory.to_device(self.device)
        
        # 数值稳定性检查
        if self.config.check_numerical_stability:
            self._check_trajectory_stability(trajectory)
        
        # 创建批量采样器
        sampler = BatchSampler(
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=False
        )
        
        # 收集所有更新统计
        all_update_stats = []
        
        # 批量更新
        for batch in sampler.sample_batches(trajectory):
            # 策略更新
            policy_stats = self.policy_updater.update_policy(
                states=batch.states,
                actions=batch.actions,
                old_log_probs=batch.log_probs,
                advantages=batch.advantages,
                returns=batch.returns
            )
            
            # 价值函数优化
            value_stats = self.value_optimizer.optimize_value_function(
                states=batch.states,
                returns=batch.returns,
                old_values=batch.values
            )
            
            # 合并统计信息
            batch_stats = {**policy_stats, **value_stats}
            all_update_stats.append(batch_stats)
        
        # 计算平均统计信息
        avg_stats = self._average_update_stats(all_update_stats)
        
        # 更新学习率
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
            avg_stats['learning_rate'] = self.lr_scheduler.get_last_lr()[0]
        else:
            avg_stats['learning_rate'] = self.config.learning_rate
        
        update_time = time.time() - update_start
        avg_stats['update_time'] = update_time
        
        # 更新训练统计
        self._update_training_stats(avg_stats)
        
        self.logger.debug(f"模型更新完成, 耗时{update_time:.2f}s")
        
        return avg_stats
    
    def _check_trajectory_stability(self, trajectory: TrajectoryData):
        """检查轨迹数据的数值稳定性"""
        check_numerical_stability(trajectory.states, "states", warn_only=True)
        check_numerical_stability(trajectory.rewards, "rewards", warn_only=True)
        check_numerical_stability(trajectory.values, "values", warn_only=True)
        check_numerical_stability(trajectory.log_probs, "log_probs", warn_only=True)
        
        if trajectory.advantages is not None:
            check_numerical_stability(trajectory.advantages, "advantages", warn_only=True)
        
        if trajectory.returns is not None:
            check_numerical_stability(trajectory.returns, "returns", warn_only=True)
    
    def _average_update_stats(self, stats_list: List[Dict[str, float]]) -> Dict[str, float]:
        """计算更新统计信息的平均值"""
        if not stats_list:
            return {}
        
        avg_stats = {}
        
        # 获取所有键
        all_keys = set()
        for stats in stats_list:
            all_keys.update(stats.keys())
        
        # 计算每个键的平均值
        for key in all_keys:
            values = [stats.get(key, 0.0) for stats in stats_list]
            avg_stats[key] = np.mean(values)
        
        return avg_stats
    
    def _update_training_stats(self, update_stats: Dict[str, float]):
        """更新训练统计信息"""
        # 提取关键统计信息
        if 'policy_loss' in update_stats:
            self.training_stats['policy_losses'].append(update_stats['policy_loss'])
        
        if 'value_loss' in update_stats:
            self.training_stats['value_losses'].append(update_stats['value_loss'])
        
        if 'entropy_loss' in update_stats:
            self.training_stats['entropy_losses'].append(update_stats['entropy_loss'])
        
        # 提取PPO特定统计
        for epoch in range(self.config.n_epochs):
            clip_key = f'epoch_{epoch}_clip_fraction'
            if clip_key in update_stats:
                self.training_stats['clip_fractions'].append(update_stats[clip_key])
                break
        
        for epoch in range(self.config.n_epochs):
            kl_key = f'epoch_{epoch}_approx_kl'
            if kl_key in update_stats:
                self.training_stats['kl_divergences'].append(update_stats[kl_key])
                break
        
        if 'explained_variance' in update_stats:
            self.training_stats['explained_variances'].append(update_stats['explained_variance'])
    
    def train(self) -> None:
        """执行完整的训练流程"""
        self.logger.info("开始PPO训练")
        self.logger.info(f"总训练步数: {self.config.total_timesteps:,}")
        self.logger.info(f"每次收集步数: {self.config.n_steps}")
        self.logger.info(f"批量大小: {self.config.batch_size}")
        
        while self.current_timestep < self.config.total_timesteps:
            # 收集经验
            trajectory = self.collect_experience(self.config.n_steps)
            
            # 更新模型
            update_stats = self.update_model(trajectory)
            
            # 创建训练指标
            metrics = self._create_training_metrics(update_stats)
            
            # 记录日志
            if self.current_timestep % self.config.log_freq == 0:
                self._log_training_progress(metrics)
            
            # 保存模型
            if self.current_timestep % self.config.save_freq == 0:
                self.save_checkpoint()
            
            # 评估模型
            if self.current_timestep % self.config.eval_freq == 0:
                self.evaluate()
        
        self.logger.info("PPO训练完成")
        
        # 保存最终模型
        self.save_checkpoint(final=True)
    
    def _create_training_metrics(self, update_stats: Dict[str, float]) -> TrainingMetrics:
        """创建训练指标"""
        # 计算FPS
        elapsed_time = time.time() - self.start_time
        fps = self.current_timestep / elapsed_time if elapsed_time > 0 else 0
        
        # 获取最近的episode统计
        recent_rewards = self.training_stats['episode_rewards'][-10:] if self.training_stats['episode_rewards'] else [0]
        recent_lengths = self.training_stats['episode_lengths'][-10:] if self.training_stats['episode_lengths'] else [0]
        
        metrics = TrainingMetrics(
            timestep=self.current_timestep,
            episode=self.current_episode,
            total_reward=np.mean(recent_rewards),
            episode_length=np.mean(recent_lengths),
            fps=fps,
            time_elapsed=elapsed_time
        )
        
        # 添加更新统计
        for key, value in update_stats.items():
            if hasattr(metrics, key):
                setattr(metrics, key, value)
        
        return metrics
    
    def _log_training_progress(self, metrics: TrainingMetrics):
        """记录训练进度"""
        progress = self.current_timestep / self.config.total_timesteps * 100
        
        self.logger.info(f"进度: {progress:.1f}% | "
                        f"步数: {self.current_timestep:,} | "
                        f"Episode: {self.current_episode} | "
                        f"奖励: {metrics.total_reward:.3f} | "
                        f"长度: {metrics.episode_length:.1f} | "
                        f"FPS: {metrics.fps:.1f}")
        
        if self.config.debug_mode:
            self.logger.debug(f"详细统计: {metrics.to_dict()}")
    
    def evaluate(self, n_episodes: int = 5) -> Dict[str, float]:
        """
        评估模型性能
        
        Args:
            n_episodes: 评估episode数量
            
        Returns:
            评估结果
        """
        self.logger.info(f"开始模型评估 ({n_episodes} episodes)")
        
        self.model.eval()
        
        eval_rewards = []
        eval_lengths = []
        
        for episode in range(n_episodes):
            obs, info = self.env.reset()
            current_obs = torch.FloatTensor(obs).to(self.device)
            
            episode_reward = 0.0
            episode_length = 0
            
            while True:
                with torch.no_grad():
                    # 使用确定性策略
                    action_dict, _, _ = self.model.get_action_and_value(
                        current_obs.unsqueeze(0), deterministic=True
                    )
                    
                    continuous_action = action_dict['continuous'].squeeze(0).cpu().numpy()
                    discrete_action = action_dict['discrete'].squeeze(0).cpu().numpy()
                    
                    env_action = {
                        'continuous': continuous_action,
                        'discrete': discrete_action
                    }
                
                next_obs, reward, terminated, truncated, step_info = self.env.step(env_action)
                
                current_obs = torch.FloatTensor(next_obs).to(self.device)
                episode_reward += reward
                episode_length += 1
                
                if terminated or truncated:
                    break
            
            eval_rewards.append(episode_reward)
            eval_lengths.append(episode_length)
        
        self.model.train()
        
        eval_results = {
            'eval_mean_reward': np.mean(eval_rewards),
            'eval_std_reward': np.std(eval_rewards),
            'eval_mean_length': np.mean(eval_lengths),
            'eval_std_length': np.std(eval_lengths)
        }
        
        self.logger.info(f"评估结果: 平均奖励={eval_results['eval_mean_reward']:.3f}±{eval_results['eval_std_reward']:.3f}")
        
        return eval_results
    
    def save_checkpoint(self, final: bool = False):
        """保存训练检查点"""
        checkpoint_name = 'final_model.pt' if final else f'checkpoint_{self.current_timestep}.pt'
        checkpoint_path = Path(self.config.save_dir) / checkpoint_name
        
        checkpoint = {
            'timestep': self.current_timestep,
            'episode': self.current_episode,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'training_stats': self.training_stats
        }
        
        if self.lr_scheduler is not None:
            checkpoint['lr_scheduler_state_dict'] = self.lr_scheduler.state_dict()
        
        torch.save(checkpoint, checkpoint_path)
        
        self.logger.info(f"检查点已保存: {checkpoint_path}")
        
        # 保存配置文件
        config_path = Path(self.config.save_dir) / 'config.json'
        with open(config_path, 'w') as f:
            # 转换配置为可序列化的字典
            config_dict = {
                key: value for key, value in self.config.__dict__.items()
                if isinstance(value, (int, float, str, bool, list, dict, type(None)))
            }
            json.dump(config_dict, f, indent=2)
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载训练检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.current_timestep = checkpoint['timestep']
        self.current_episode = checkpoint['episode']
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_stats = checkpoint['training_stats']
        
        if 'lr_scheduler_state_dict' in checkpoint and self.lr_scheduler is not None:
            self.lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])
        
        self.logger.info(f"检查点已加载: {checkpoint_path}")
        self.logger.info(f"恢复训练 - 步数: {self.current_timestep}, Episode: {self.current_episode}")
    
    def get_training_stats(self) -> Dict[str, Any]:
        """获取训练统计信息"""
        stats = self.training_stats.copy()
        
        # 添加当前状态
        stats['current_timestep'] = self.current_timestep
        stats['current_episode'] = self.current_episode
        stats['training_progress'] = self.current_timestep / self.config.total_timesteps
        
        # 添加组件统计
        stats['policy_updater_stats'] = self.policy_updater.get_update_stats()
        stats['value_optimizer_stats'] = self.value_optimizer.get_optimization_stats()
        
        return stats


if __name__ == "__main__":
    # 测试PPO训练器
    import logging
    from src.models import create_ppo_network
    from src.environment import create_student_environment
    
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # 创建配置
    config = PPOConfig(
        learning_rate=3e-4,
        batch_size=64,
        n_epochs=4,
        n_steps=128,  # 较小的步数用于测试
        total_timesteps=1000,  # 较小的总步数用于测试
        save_freq=500,
        log_freq=100,
        device='cpu',  # 使用CPU进行测试
        debug_mode=True
    )
    
    # 创建环境
    env_config = {
        'data_path': 's:/xxq/PPO/myppo/data/processed/student_data_22d.csv',
        'max_episode_steps': 50
    }
    env = create_student_environment(**env_config)
    
    # 创建模型
    model = create_ppo_network(
        state_dim=37,
        continuous_action_dim=5,
        discrete_action_dims=[4, 3, 3, 2],
        hidden_dims=[128, 128]  # 较小的网络用于测试
    )
    
    # 创建训练器
    trainer = PPOTrainer(model, env, config)
    
    logger.info("开始PPO训练器测试...")
    
    # 测试经验收集
    logger.info("测试经验收集...")
    trajectory = trainer.collect_experience(n_steps=32)
    
    logger.info(f"收集的轨迹:")
    logger.info(f"  状态形状: {trajectory.states.shape}")
    logger.info(f"  奖励形状: {trajectory.rewards.shape}")
    logger.info(f"  优势函数形状: {trajectory.advantages.shape}")
    logger.info(f"  总奖励: {trajectory.total_reward:.3f}")
    
    # 测试模型更新
    logger.info("测试模型更新...")
    update_stats = trainer.update_model(trajectory)
    
    logger.info("更新统计:")
    for key, value in update_stats.items():
        if isinstance(value, float):
            logger.info(f"  {key}: {value:.6f}")
    
    # 测试评估
    logger.info("测试模型评估...")
    eval_results = trainer.evaluate(n_episodes=2)
    
    logger.info("评估结果:")
    for key, value in eval_results.items():
        logger.info(f"  {key}: {value:.3f}")
    
    # 测试保存和加载
    logger.info("测试检查点保存...")
    trainer.save_checkpoint()
    
    # 获取训练统计
    training_stats = trainer.get_training_stats()
    logger.info(f"训练统计信息包含 {len(training_stats)} 个项目")
    
    logger.info("PPO训练器测试完成！")