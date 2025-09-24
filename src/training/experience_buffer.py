"""
经验收集与存储模块

实现PPO算法的经验缓冲区，支持高效的轨迹样本存储、并行化经验收集和完整的episode分段存储。
提供灵活的批量采样和数据预处理功能。

Author: sunsky
功能: PPO算法的经验数据管理和存储
TODO: 添加优先级经验回放，实现内存映射存储优化
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Union, NamedTuple, Iterator
from dataclasses import dataclass, field
import logging
from collections import defaultdict
import threading
import queue
import time


@dataclass
class TrajectoryData:
    """
    轨迹数据结构
    
    存储单个轨迹的完整信息，包括状态、动作、奖励、价值估计等。
    """
    # 基础轨迹数据
    states: torch.Tensor                    # 状态序列 [T, state_dim]
    actions: Dict[str, torch.Tensor]        # 动作序列 {'continuous': [T, cont_dim], 'discrete': [T, disc_dim]}
    rewards: torch.Tensor                   # 奖励序列 [T]
    values: torch.Tensor                    # 价值估计 [T]
    log_probs: torch.Tensor                 # 对数概率 [T]
    dones: torch.Tensor                     # 终止标志 [T]
    
    # GAE相关数据
    advantages: Optional[torch.Tensor] = None      # 优势函数 [T]
    returns: Optional[torch.Tensor] = None         # 回报 [T]
    
    # 元数据
    episode_id: int = 0                     # Episode ID
    trajectory_length: int = 0              # 轨迹长度
    total_reward: float = 0.0               # 总奖励
    
    def __post_init__(self):
        """后处理初始化"""
        if self.trajectory_length == 0:
            self.trajectory_length = len(self.states)
        
        if self.total_reward == 0.0:
            self.total_reward = float(self.rewards.sum())
    
    def to_device(self, device: torch.device) -> 'TrajectoryData':
        """将数据移动到指定设备"""
        return TrajectoryData(
            states=self.states.to(device),
            actions={k: v.to(device) for k, v in self.actions.items()},
            rewards=self.rewards.to(device),
            values=self.values.to(device),
            log_probs=self.log_probs.to(device),
            dones=self.dones.to(device),
            advantages=self.advantages.to(device) if self.advantages is not None else None,
            returns=self.returns.to(device) if self.returns is not None else None,
            episode_id=self.episode_id,
            trajectory_length=self.trajectory_length,
            total_reward=self.total_reward
        )
    
    def slice(self, start: int, end: int) -> 'TrajectoryData':
        """切片操作"""
        return TrajectoryData(
            states=self.states[start:end],
            actions={k: v[start:end] for k, v in self.actions.items()},
            rewards=self.rewards[start:end],
            values=self.values[start:end],
            log_probs=self.log_probs[start:end],
            dones=self.dones[start:end],
            advantages=self.advantages[start:end] if self.advantages is not None else None,
            returns=self.returns[start:end] if self.returns is not None else None,
            episode_id=self.episode_id,
            trajectory_length=end - start,
            total_reward=float(self.rewards[start:end].sum())
        )


class BatchSampler:
    """
    批量采样器
    
    从经验缓冲区中采样批量数据，支持多种采样策略。
    """
    
    def __init__(
        self,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False
    ):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        
        self.logger = logging.getLogger(__name__)
    
    def sample_batches(self, trajectory: TrajectoryData) -> Iterator[TrajectoryData]:
        """
        从轨迹中采样批量数据
        
        Args:
            trajectory: 轨迹数据
            
        Yields:
            批量轨迹数据
        """
        total_length = trajectory.trajectory_length
        
        # 生成索引
        indices = torch.randperm(total_length) if self.shuffle else torch.arange(total_length)
        
        # 批量采样
        for i in range(0, total_length, self.batch_size):
            end_idx = min(i + self.batch_size, total_length)
            
            # 检查是否丢弃最后一个不完整的批次
            if self.drop_last and end_idx - i < self.batch_size:
                break
            
            batch_indices = indices[i:end_idx]
            
            # 创建批量数据
            batch_trajectory = TrajectoryData(
                states=trajectory.states[batch_indices],
                actions={k: v[batch_indices] for k, v in trajectory.actions.items()},
                rewards=trajectory.rewards[batch_indices],
                values=trajectory.values[batch_indices],
                log_probs=trajectory.log_probs[batch_indices],
                dones=trajectory.dones[batch_indices],
                advantages=trajectory.advantages[batch_indices] if trajectory.advantages is not None else None,
                returns=trajectory.returns[batch_indices] if trajectory.returns is not None else None,
                episode_id=trajectory.episode_id,
                trajectory_length=len(batch_indices),
                total_reward=float(trajectory.rewards[batch_indices].sum())
            )
            
            yield batch_trajectory


class ExperienceBuffer:
    """
    经验缓冲区
    
    高效存储和管理PPO算法的经验数据，支持并行化收集和灵活的数据访问。
    """
    
    def __init__(
        self,
        capacity: int = 10000,
        device: torch.device = torch.device('cpu'),
        enable_parallel: bool = True,
        num_workers: int = 4
    ):
        """
        初始化经验缓冲区
        
        Args:
            capacity: 缓冲区容量
            device: 存储设备
            enable_parallel: 是否启用并行收集
            num_workers: 并行工作线程数
        """
        self.capacity = capacity
        self.device = device
        self.enable_parallel = enable_parallel
        self.num_workers = num_workers
        
        # 存储结构
        self.trajectories: List[TrajectoryData] = []
        self.episode_boundaries: List[Tuple[int, int]] = []  # (start_idx, end_idx)
        self.current_size = 0
        self.episode_count = 0
        
        # 并行收集相关
        if self.enable_parallel:
            self.collection_queue = queue.Queue(maxsize=num_workers * 2)
            self.worker_threads: List[threading.Thread] = []
            self.stop_event = threading.Event()
        
        # 统计信息
        self.stats = {
            'total_steps': 0,
            'total_episodes': 0,
            'total_reward': 0.0,
            'avg_episode_length': 0.0,
            'avg_episode_reward': 0.0
        }
        
        # 线程锁
        self._lock = threading.Lock()
        
        self.logger = logging.getLogger(__name__)
        
    def add_trajectory(self, trajectory: TrajectoryData) -> None:
        """
        添加轨迹数据
        
        Args:
            trajectory: 轨迹数据
        """
        with self._lock:
            # 移动到指定设备
            trajectory = trajectory.to_device(self.device)
            
            # 检查容量
            if self.current_size >= self.capacity:
                self._remove_oldest_trajectory()
            
            # 添加轨迹
            self.trajectories.append(trajectory)
            
            # 更新episode边界
            start_idx = self.current_size
            end_idx = start_idx + trajectory.trajectory_length
            self.episode_boundaries.append((start_idx, end_idx))
            
            # 更新统计信息
            self.current_size += trajectory.trajectory_length
            self.episode_count += 1
            
            self._update_stats(trajectory)
            
            self.logger.debug(f"添加轨迹: Episode {trajectory.episode_id}, 长度 {trajectory.trajectory_length}")
    
    def _remove_oldest_trajectory(self) -> None:
        """移除最旧的轨迹"""
        if not self.trajectories:
            return
        
        oldest_trajectory = self.trajectories.pop(0)
        oldest_boundary = self.episode_boundaries.pop(0)
        
        # 更新大小和统计
        self.current_size -= oldest_trajectory.trajectory_length
        self.episode_count -= 1
        
        # 调整episode边界索引
        removed_length = oldest_trajectory.trajectory_length
        self.episode_boundaries = [
            (start - removed_length, end - removed_length)
            for start, end in self.episode_boundaries
        ]
        
        self.logger.debug(f"移除最旧轨迹: Episode {oldest_trajectory.episode_id}")
    
    def _update_stats(self, trajectory: TrajectoryData) -> None:
        """更新统计信息"""
        self.stats['total_steps'] += trajectory.trajectory_length
        self.stats['total_episodes'] += 1
        self.stats['total_reward'] += trajectory.total_reward
        
        # 计算平均值
        if self.stats['total_episodes'] > 0:
            self.stats['avg_episode_length'] = self.stats['total_steps'] / self.stats['total_episodes']
            self.stats['avg_episode_reward'] = self.stats['total_reward'] / self.stats['total_episodes']
    
    def get_all_trajectories(self) -> TrajectoryData:
        """
        获取所有轨迹数据的合并版本
        
        Returns:
            合并的轨迹数据
        """
        with self._lock:
            if not self.trajectories:
                raise ValueError("缓冲区为空")
            
            # 合并所有轨迹
            all_states = torch.cat([traj.states for traj in self.trajectories], dim=0)
            
            # 合并动作
            all_actions = {}
            for key in self.trajectories[0].actions.keys():
                all_actions[key] = torch.cat([traj.actions[key] for traj in self.trajectories], dim=0)
            
            all_rewards = torch.cat([traj.rewards for traj in self.trajectories], dim=0)
            all_values = torch.cat([traj.values for traj in self.trajectories], dim=0)
            all_log_probs = torch.cat([traj.log_probs for traj in self.trajectories], dim=0)
            all_dones = torch.cat([traj.dones for traj in self.trajectories], dim=0)
            
            # 合并GAE数据（如果存在）
            all_advantages = None
            all_returns = None
            
            if all(traj.advantages is not None for traj in self.trajectories):
                all_advantages = torch.cat([traj.advantages for traj in self.trajectories], dim=0)
            
            if all(traj.returns is not None for traj in self.trajectories):
                all_returns = torch.cat([traj.returns for traj in self.trajectories], dim=0)
            
            return TrajectoryData(
                states=all_states,
                actions=all_actions,
                rewards=all_rewards,
                values=all_values,
                log_probs=all_log_probs,
                dones=all_dones,
                advantages=all_advantages,
                returns=all_returns,
                episode_id=-1,  # 合并数据没有单一episode ID
                trajectory_length=self.current_size,
                total_reward=sum(traj.total_reward for traj in self.trajectories)
            )
    
    def get_episode_trajectories(self, episode_ids: Optional[List[int]] = None) -> List[TrajectoryData]:
        """
        获取指定episode的轨迹数据
        
        Args:
            episode_ids: Episode ID列表，None表示获取所有
            
        Returns:
            轨迹数据列表
        """
        with self._lock:
            if episode_ids is None:
                return self.trajectories.copy()
            
            return [traj for traj in self.trajectories if traj.episode_id in episode_ids]
    
    def sample_batch(self, batch_size: int, shuffle: bool = True) -> TrajectoryData:
        """
        采样批量数据
        
        Args:
            batch_size: 批量大小
            shuffle: 是否随机打乱
            
        Returns:
            批量轨迹数据
        """
        all_trajectories = self.get_all_trajectories()
        
        if batch_size >= all_trajectories.trajectory_length:
            return all_trajectories
        
        # 随机采样索引
        if shuffle:
            indices = torch.randperm(all_trajectories.trajectory_length)[:batch_size]
        else:
            indices = torch.arange(batch_size)
        
        return TrajectoryData(
            states=all_trajectories.states[indices],
            actions={k: v[indices] for k, v in all_trajectories.actions.items()},
            rewards=all_trajectories.rewards[indices],
            values=all_trajectories.values[indices],
            log_probs=all_trajectories.log_probs[indices],
            dones=all_trajectories.dones[indices],
            advantages=all_trajectories.advantages[indices] if all_trajectories.advantages is not None else None,
            returns=all_trajectories.returns[indices] if all_trajectories.returns is not None else None,
            episode_id=-1,
            trajectory_length=batch_size,
            total_reward=float(all_trajectories.rewards[indices].sum())
        )
    
    def create_batch_sampler(self, batch_size: int, shuffle: bool = True, drop_last: bool = False) -> BatchSampler:
        """
        创建批量采样器
        
        Args:
            batch_size: 批量大小
            shuffle: 是否随机打乱
            drop_last: 是否丢弃最后不完整的批次
            
        Returns:
            批量采样器
        """
        return BatchSampler(batch_size, shuffle, drop_last)
    
    def clear(self) -> None:
        """清空缓冲区"""
        with self._lock:
            self.trajectories.clear()
            self.episode_boundaries.clear()
            self.current_size = 0
            self.episode_count = 0
            
            # 重置统计信息
            self.stats = {
                'total_steps': 0,
                'total_episodes': 0,
                'total_reward': 0.0,
                'avg_episode_length': 0.0,
                'avg_episode_reward': 0.0
            }
            
            self.logger.info("经验缓冲区已清空")
    
    def get_stats(self) -> Dict[str, float]:
        """获取统计信息"""
        with self._lock:
            return self.stats.copy()
    
    def is_empty(self) -> bool:
        """检查缓冲区是否为空"""
        return self.current_size == 0
    
    def is_full(self) -> bool:
        """检查缓冲区是否已满"""
        return self.current_size >= self.capacity
    
    def __len__(self) -> int:
        """返回当前存储的步数"""
        return self.current_size
    
    def __repr__(self) -> str:
        """字符串表示"""
        return (f"ExperienceBuffer(capacity={self.capacity}, "
                f"current_size={self.current_size}, "
                f"episodes={self.episode_count}, "
                f"device={self.device})")


class ParallelExperienceCollector:
    """
    并行经验收集器
    
    支持多线程并行收集经验数据，提高数据收集效率。
    """
    
    def __init__(
        self,
        buffer: ExperienceBuffer,
        num_workers: int = 4,
        max_queue_size: int = 100
    ):
        """
        初始化并行收集器
        
        Args:
            buffer: 经验缓冲区
            num_workers: 工作线程数
            max_queue_size: 队列最大大小
        """
        self.buffer = buffer
        self.num_workers = num_workers
        self.max_queue_size = max_queue_size
        
        # 任务队列和结果队列
        self.task_queue = queue.Queue(maxsize=max_queue_size)
        self.result_queue = queue.Queue()
        
        # 工作线程
        self.workers: List[threading.Thread] = []
        self.stop_event = threading.Event()
        
        # 统计信息
        self.collection_stats = {
            'tasks_submitted': 0,
            'tasks_completed': 0,
            'collection_time': 0.0
        }
        
        self.logger = logging.getLogger(__name__)
        
        # 启动工作线程
        self._start_workers()
    
    def _start_workers(self) -> None:
        """启动工作线程"""
        for i in range(self.num_workers):
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"ExperienceWorker-{i}",
                daemon=True
            )
            worker.start()
            self.workers.append(worker)
        
        self.logger.info(f"启动 {self.num_workers} 个经验收集工作线程")
    
    def _worker_loop(self) -> None:
        """工作线程主循环"""
        while not self.stop_event.is_set():
            try:
                # 获取任务
                task = self.task_queue.get(timeout=1.0)
                if task is None:  # 停止信号
                    break
                
                # 执行任务
                start_time = time.time()
                result = self._process_task(task)
                end_time = time.time()
                
                # 提交结果
                self.result_queue.put({
                    'result': result,
                    'processing_time': end_time - start_time
                })
                
                self.task_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                self.logger.error(f"工作线程处理任务时出错: {e}")
                self.task_queue.task_done()
    
    def _process_task(self, task: Dict) -> TrajectoryData:
        """
        处理单个收集任务
        
        Args:
            task: 任务字典
            
        Returns:
            处理后的轨迹数据
        """
        # 这里应该实现具体的经验收集逻辑
        # 例如：运行环境、收集轨迹等
        # 目前返回占位符
        return task.get('trajectory_data')
    
    def submit_collection_task(self, task: Dict) -> None:
        """
        提交收集任务
        
        Args:
            task: 收集任务
        """
        try:
            self.task_queue.put(task, timeout=5.0)
            self.collection_stats['tasks_submitted'] += 1
        except queue.Full:
            self.logger.warning("任务队列已满，丢弃任务")
    
    def collect_results(self, timeout: float = 10.0) -> List[TrajectoryData]:
        """
        收集处理结果
        
        Args:
            timeout: 超时时间
            
        Returns:
            轨迹数据列表
        """
        results = []
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            try:
                result_data = self.result_queue.get(timeout=1.0)
                results.append(result_data['result'])
                
                # 更新统计
                self.collection_stats['tasks_completed'] += 1
                self.collection_stats['collection_time'] += result_data['processing_time']
                
            except queue.Empty:
                if self.result_queue.empty():
                    break
        
        return results
    
    def stop(self) -> None:
        """停止并行收集器"""
        self.stop_event.set()
        
        # 发送停止信号给所有工作线程
        for _ in range(self.num_workers):
            try:
                self.task_queue.put(None, timeout=1.0)
            except queue.Full:
                pass
        
        # 等待工作线程结束
        for worker in self.workers:
            worker.join(timeout=5.0)
        
        self.logger.info("并行经验收集器已停止")
    
    def get_stats(self) -> Dict[str, Union[int, float]]:
        """获取收集统计信息"""
        return self.collection_stats.copy()


if __name__ == "__main__":
    # 测试经验缓冲区
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # 创建经验缓冲区
    buffer = ExperienceBuffer(capacity=1000, device=torch.device('cpu'))
    
    # 创建测试轨迹数据
    trajectory_length = 50
    state_dim = 37
    continuous_action_dim = 5
    discrete_action_dim = 4
    
    test_trajectory = TrajectoryData(
        states=torch.randn(trajectory_length, state_dim),
        actions={
            'continuous': torch.randn(trajectory_length, continuous_action_dim),
            'discrete': torch.randint(0, 4, (trajectory_length, discrete_action_dim))
        },
        rewards=torch.randn(trajectory_length),
        values=torch.randn(trajectory_length),
        log_probs=torch.randn(trajectory_length),
        dones=torch.zeros(trajectory_length, dtype=torch.bool),
        episode_id=1,
        total_reward=10.5
    )
    
    # 测试添加轨迹
    logger.info("测试添加轨迹...")
    buffer.add_trajectory(test_trajectory)
    
    logger.info(f"缓冲区状态: {buffer}")
    logger.info(f"统计信息: {buffer.get_stats()}")
    
    # 测试批量采样
    logger.info("\n测试批量采样...")
    batch_size = 32
    batch_data = buffer.sample_batch(batch_size)
    
    logger.info(f"批量数据形状:")
    logger.info(f"  状态: {batch_data.states.shape}")
    logger.info(f"  连续动作: {batch_data.actions['continuous'].shape}")
    logger.info(f"  离散动作: {batch_data.actions['discrete'].shape}")
    logger.info(f"  奖励: {batch_data.rewards.shape}")
    
    # 测试批量采样器
    logger.info("\n测试批量采样器...")
    sampler = buffer.create_batch_sampler(batch_size=16, shuffle=True)
    
    all_data = buffer.get_all_trajectories()
    batch_count = 0
    
    for batch in sampler.sample_batches(all_data):
        batch_count += 1
        logger.info(f"批次 {batch_count}: 大小 {batch.trajectory_length}")
        
        if batch_count >= 3:  # 只显示前3个批次
            break
    
    logger.info("经验缓冲区测试完成！")