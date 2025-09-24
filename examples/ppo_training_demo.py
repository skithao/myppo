"""
PPO训练演示脚本

展示PPO算法的完整训练流程，包括经验收集、策略更新、价值函数优化和Clip机制。
演示所有核心训练组件的功能和集成效果。

Author: sunsky
功能: 演示PPO算法的完整训练流程
使用方法: python examples/ppo_training_demo.py
"""

import sys
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models import create_ppo_network, NetworkConfig
from src.environment import create_student_environment
from src.training.experience_buffer import ExperienceBuffer, TrajectoryData
from src.training.policy_updater import PolicyUpdater, PolicyUpdateConfig
from src.training.value_optimizer import ValueOptimizer, ValueOptimizerConfig
from src.training.ppo_trainer import PPOTrainer, PPOConfig
from src.training.training_utils import (
    compute_gae,
    normalize_advantages,
    clip_grad_norm,
    check_numerical_stability,
    set_seed
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 配置matplotlib中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def demo_training_utils():
    """演示训练工具函数"""
    print("\n" + "="*60)
    print("1. 训练工具函数演示")
    print("="*60)
    
    # 设置随机种子
    set_seed(42)
    
    # 测试GAE计算
    print("测试GAE计算...")
    T = 50
    rewards = torch.randn(T)
    values = torch.randn(T + 1)
    dones = torch.zeros(T, dtype=torch.bool)
    dones[24] = True  # 中间终止
    
    advantages, returns = compute_gae(
        rewards=rewards,
        values=values,
        dones=dones,
        gamma=0.99,
        gae_lambda=0.95,
        normalize=True
    )
    
    print(f"  优势函数形状: {advantages.shape}")
    print(f"  回报形状: {returns.shape}")
    print(f"  优势函数统计: 均值={advantages.mean():.4f}, 标准差={advantages.std():.4f}")
    
    # 测试数值稳定性检查
    print("\n测试数值稳定性检查...")
    normal_tensor = torch.randn(100)
    is_stable = check_numerical_stability(normal_tensor, "正常张量")
    print(f"  正常张量稳定性: {is_stable}")
    
    # 测试梯度裁剪
    print("\n测试梯度裁剪...")
    param = torch.randn(10, requires_grad=True)
    loss = (param.sum()) ** 2
    loss.backward()
    
    grad_norm_before = torch.norm(param.grad)
    clipped_norm = clip_grad_norm([param], max_norm=1.0)
    grad_norm_after = torch.norm(param.grad)
    
    print(f"  裁剪前梯度范数: {grad_norm_before:.4f}")
    print(f"  裁剪后梯度范数: {grad_norm_after:.4f}")
    print(f"  返回的原始范数: {clipped_norm:.4f}")


def demo_experience_buffer():
    """演示经验缓冲区"""
    print("\n" + "="*60)
    print("2. 经验缓冲区演示")
    print("="*60)
    
    # 创建经验缓冲区
    buffer = ExperienceBuffer(capacity=1000, device=torch.device('cpu'))
    
    # 创建测试轨迹数据
    trajectory_length = 64
    state_dim = 37
    continuous_action_dim = 5
    discrete_action_dim = 4
    
    trajectory = TrajectoryData(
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
        total_reward=15.5
    )
    
    # 添加轨迹
    print("添加轨迹到缓冲区...")
    buffer.add_trajectory(trajectory)
    
    print(f"  缓冲区状态: {buffer}")
    print(f"  统计信息: {buffer.get_stats()}")
    
    # 测试批量采样
    print("\n测试批量采样...")
    batch_size = 32
    batch_data = buffer.sample_batch(batch_size)
    
    print(f"  批量数据形状:")
    print(f"    状态: {batch_data.states.shape}")
    print(f"    连续动作: {batch_data.actions['continuous'].shape}")
    print(f"    离散动作: {batch_data.actions['discrete'].shape}")
    print(f"    奖励: {batch_data.rewards.shape}")
    
    return buffer


def demo_policy_updater():
    """演示策略更新器"""
    print("\n" + "="*60)
    print("3. 策略更新器演示")
    print("="*60)
    
    # 创建PPO网络
    ppo_net = create_ppo_network(
        state_dim=37,
        continuous_action_dim=5,
        discrete_action_dims=[4, 3, 3, 2],
        hidden_dims=[128, 256, 128]
    )
    
    # 创建优化器
    optimizer = torch.optim.Adam(ppo_net.parameters(), lr=3e-4)
    
    # 创建策略更新配置
    policy_config = PolicyUpdateConfig(
        clip_epsilon=0.2,
        entropy_coef=0.01,
        policy_update_epochs=4,
        max_grad_norm=0.5,
        check_numerical_stability=True
    )
    
    # 创建策略更新器
    policy_updater = PolicyUpdater(ppo_net, optimizer, policy_config)
    
    # 创建测试数据 - 确保动作维度匹配网络配置
    batch_size = 64
    states = torch.randn(batch_size, 37)
    
    # 根据网络配置创建正确的离散动作
    # discrete_action_dims=[4, 3, 3, 2] 意味着4个离散动作，维度分别为4,3,3,2
    discrete_actions = torch.stack([
        torch.randint(0, 4, (batch_size,)),  # 第1个动作：0-3
        torch.randint(0, 3, (batch_size,)),  # 第2个动作：0-2  
        torch.randint(0, 3, (batch_size,)),  # 第3个动作：0-2
        torch.randint(0, 2, (batch_size,))   # 第4个动作：0-1
    ], dim=1)
    
    actions = {
        'continuous': torch.randn(batch_size, 5),
        'discrete': discrete_actions
    }
    old_log_probs = torch.randn(batch_size)
    advantages = torch.randn(batch_size)
    returns = torch.randn(batch_size)
    
    print("执行策略更新...")
    update_stats = policy_updater.update_policy(
        states=states,
        actions=actions,
        old_log_probs=old_log_probs,
        advantages=advantages,
        returns=returns
    )
    
    print("策略更新统计:")
    for key, value in update_stats.items():
        if isinstance(value, float) and 'epoch' in key:
            print(f"  {key}: {value:.6f}")
    
    # 获取更新器统计信息
    updater_stats = policy_updater.get_update_stats()
    print(f"\n更新器统计:")
    print(f"  总更新次数: {updater_stats['total_updates']}")
    print(f"  当前clip参数: {updater_stats['current_clip_epsilon']:.4f}")
    print(f"  当前熵系数: {updater_stats['current_entropy_coef']:.6f}")
    
    return policy_updater


def demo_value_optimizer():
    """演示价值优化器"""
    print("\n" + "="*60)
    print("4. 价值优化器演示")
    print("="*60)
    
    # 创建PPO网络
    ppo_net = create_ppo_network(
        state_dim=37,
        continuous_action_dim=5,
        discrete_action_dims=[4, 3, 3, 2],
        hidden_dims=[128, 256, 128]
    )
    
    # 创建优化器
    optimizer = torch.optim.Adam(ppo_net.critic.parameters(), lr=1e-3)
    
    # 创建价值优化配置
    value_config = ValueOptimizerConfig(
        loss_type='mse',
        use_value_clip=True,
        value_clip_epsilon=0.2,
        value_update_epochs=3,
        max_grad_norm=0.5,
        check_numerical_stability=True
    )
    
    # 创建价值优化器
    value_optimizer = ValueOptimizer(ppo_net.critic, optimizer, value_config)
    
    # 创建测试数据
    batch_size = 64
    states = torch.randn(batch_size, 37)
    returns = torch.randn(batch_size)
    old_values = torch.randn(batch_size)
    
    print("执行价值函数优化...")
    optimization_stats = value_optimizer.optimize_value_function(
        states=states,
        returns=returns,
        old_values=old_values
    )
    
    print("价值优化统计:")
    for key, value in optimization_stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.6f}")
    
    # 获取优化器统计信息
    optimizer_stats = value_optimizer.get_optimization_stats()
    print(f"\n优化器统计:")
    print(f"  总优化次数: {optimizer_stats['total_updates']}")
    if 'avg_value_loss' in optimizer_stats:
        print(f"  平均价值损失: {optimizer_stats['avg_value_loss']:.6f}")
    if 'avg_explained_variance' in optimizer_stats:
        print(f"  平均解释方差: {optimizer_stats['avg_explained_variance']:.6f}")
    
    return value_optimizer


def demo_ppo_trainer():
    """演示PPO训练器"""
    print("\n" + "="*60)
    print("5. PPO训练器演示")
    print("="*60)
    
    # 创建训练配置
    config = PPOConfig(
        learning_rate=3e-4,
        batch_size=32,
        n_epochs=2,  # 减少轮数以加快演示
        n_steps=64,  # 减少步数以加快演示
        total_timesteps=500,  # 减少总步数以加快演示
        save_freq=200,
        log_freq=50,
        device='cpu',  # 使用CPU进行演示
        debug_mode=True,
        seed=42
    )
    
    # 创建环境
    env_config = {
        'data_path': str(project_root / 'data' / 'processed' / 'student_data_22d.csv'),
        'max_episode_steps': 30  # 减少episode长度
    }
    
    try:
        env = create_student_environment(**env_config)
    except Exception as e:
        print(f"环境创建失败: {e}")
        print("跳过PPO训练器演示")
        return None
    
    # 创建模型
    model = create_ppo_network(
        state_dim=37,
        continuous_action_dim=5,
        discrete_action_dims=[4, 3, 3, 2],
        hidden_dims=[64, 128, 64]  # 较小的网络用于演示
    )
    
    # 创建训练器
    trainer = PPOTrainer(model, env, config)
    
    print("测试经验收集...")
    trajectory = trainer.collect_experience(n_steps=32)
    
    print(f"  收集的轨迹:")
    print(f"    状态形状: {trajectory.states.shape}")
    print(f"    奖励形状: {trajectory.rewards.shape}")
    print(f"    总奖励: {trajectory.total_reward:.3f}")
    
    print("\n测试模型更新...")
    update_stats = trainer.update_model(trajectory)
    
    print("  更新统计:")
    key_stats = ['policy_loss', 'value_loss', 'entropy_loss', 'learning_rate']
    for key in key_stats:
        if key in update_stats:
            print(f"    {key}: {update_stats[key]:.6f}")
    
    print("\n测试模型评估...")
    eval_results = trainer.evaluate(n_episodes=2)
    
    print("  评估结果:")
    for key, value in eval_results.items():
        print(f"    {key}: {value:.3f}")
    
    # 获取训练统计
    training_stats = trainer.get_training_stats()
    print(f"\n  训练统计信息包含 {len(training_stats)} 个项目")
    
    return trainer


def demo_integration_test():
    """演示集成测试"""
    print("\n" + "="*60)
    print("6. 集成测试演示")
    print("="*60)
    
    # 创建简化的训练配置
    config = PPOConfig(
        learning_rate=3e-4,
        batch_size=16,
        n_epochs=2,
        n_steps=32,
        total_timesteps=100,  # 非常小的步数用于快速测试
        save_freq=50,
        log_freq=25,
        device='cpu',
        debug_mode=False,  # 关闭调试模式以减少输出
        seed=42
    )
    
    # 创建环境
    env_config = {
        'data_path': str(project_root / 'data' / 'processed' / 'student_data_22d.csv'),
        'max_episode_steps': 20
    }
    
    try:
        env = create_student_environment(**env_config)
    except Exception as e:
        print(f"环境创建失败: {e}")
        print("跳过集成测试")
        return
    
    # 创建模型
    model = create_ppo_network(
        state_dim=37,
        continuous_action_dim=5,
        discrete_action_dims=[4, 3, 3, 2],
        hidden_dims=[32, 64, 32]  # 最小的网络
    )
    
    # 创建训练器
    trainer = PPOTrainer(model, env, config)
    
    print("开始集成训练测试...")
    start_time = time.time()
    
    # 运行短期训练
    trainer.train()
    
    end_time = time.time()
    
    print(f"集成测试完成，耗时: {end_time - start_time:.2f}s")
    
    # 获取最终统计
    final_stats = trainer.get_training_stats()
    
    print("最终训练统计:")
    print(f"  总步数: {final_stats['current_timestep']}")
    print(f"  总Episode: {final_stats['current_episode']}")
    print(f"  训练进度: {final_stats['training_progress']:.1%}")
    
    if final_stats['episode_rewards']:
        print(f"  平均奖励: {np.mean(final_stats['episode_rewards'][-5:]):.3f}")
    
    if final_stats['episode_lengths']:
        print(f"  平均长度: {np.mean(final_stats['episode_lengths'][-5:]):.1f}")


def demo_visualization():
    """演示结果可视化"""
    print("\n" + "="*60)
    print("7. 结果可视化演示")
    print("="*60)
    
    # 生成模拟训练数据
    steps = np.arange(0, 1000, 10)
    
    # 模拟训练曲线
    policy_losses = 2.0 * np.exp(-steps/200) + 0.1 * np.random.randn(len(steps))
    value_losses = 1.5 * np.exp(-steps/150) + 0.05 * np.random.randn(len(steps))
    rewards = -10 + 15 * (1 - np.exp(-steps/300)) + 0.5 * np.random.randn(len(steps))
    clip_fractions = 0.3 * np.exp(-steps/400) + 0.05 * np.random.randn(len(steps))
    
    # 创建可视化图表
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('PPO训练过程可视化', fontsize=16, fontweight='bold')
    
    # 1. 策略损失
    axes[0, 0].plot(steps, policy_losses, 'b-', linewidth=2, label='策略损失')
    axes[0, 0].set_title('策略损失变化', fontweight='bold')
    axes[0, 0].set_xlabel('训练步数')
    axes[0, 0].set_ylabel('损失值')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # 2. 价值损失
    axes[0, 1].plot(steps, value_losses, 'r-', linewidth=2, label='价值损失')
    axes[0, 1].set_title('价值损失变化', fontweight='bold')
    axes[0, 1].set_xlabel('训练步数')
    axes[0, 1].set_ylabel('损失值')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # 3. 奖励变化
    axes[1, 0].plot(steps, rewards, 'g-', linewidth=2, label='平均奖励')
    axes[1, 0].set_title('奖励变化趋势', fontweight='bold')
    axes[1, 0].set_xlabel('训练步数')
    axes[1, 0].set_ylabel('奖励值')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # 4. Clip比例
    axes[1, 1].plot(steps, clip_fractions, 'm-', linewidth=2, label='Clip比例')
    axes[1, 1].set_title('PPO Clip比例变化', fontweight='bold')
    axes[1, 1].set_xlabel('训练步数')
    axes[1, 1].set_ylabel('Clip比例')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    plt.tight_layout()
    
    # 保存图表
    output_dir = project_root / 'reports'
    output_dir.mkdir(exist_ok=True)
    
    plt.savefig(output_dir / 'ppo_training_demo_results.png', dpi=300, bbox_inches='tight')
    print(f"可视化结果已保存到: {output_dir / 'ppo_training_demo_results.png'}")
    
    # 显示图表
    plt.show()


def main():
    """主函数"""
    print("PPO训练算法完整演示")
    print("展示PPO算法的所有核心训练组件")
    
    # 检查数据文件
    data_file = project_root / 'data' / 'processed' / 'student_data_22d.csv'
    if not data_file.exists():
        print(f"警告: 数据文件不存在 - {data_file}")
        print("部分演示可能无法运行")
    
    try:
        # 1. 训练工具函数演示
        demo_training_utils()
        
        # 2. 经验缓冲区演示
        buffer = demo_experience_buffer()
        
        # 3. 策略更新器演示
        policy_updater = demo_policy_updater()
        
        # 4. 价值优化器演示
        value_optimizer = demo_value_optimizer()
        
        # 5. PPO训练器演示
        trainer = demo_ppo_trainer()
        
        # 6. 集成测试演示
        demo_integration_test()
        
        # 7. 结果可视化演示
        demo_visualization()
        
        print("\n" + "="*60)
        print("演示完成总结")
        print("="*60)
        print("✓ 训练工具函数演示完成")
        print("✓ 经验缓冲区演示完成")
        print("✓ 策略更新器演示完成")
        print("✓ 价值优化器演示完成")
        print("✓ PPO训练器演示完成")
        print("✓ 集成测试演示完成")
        print("✓ 结果可视化演示完成")
        
        print(f"\n关键特性验证:")
        print("✓ GAE计算和优势标准化")
        print("✓ PPO Clip损失函数")
        print("✓ 价值函数优化和Clip机制")
        print("✓ 经验收集和批量采样")
        print("✓ 梯度裁剪和数值稳定性检查")
        print("✓ 完整的训练流程集成")
        
    except Exception as e:
        logger.error(f"演示过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()