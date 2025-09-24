"""
PPO神经网络架构演示脚本

展示基于PyTorch的PPO算法神经网络架构的创建、配置和使用方法。
包含Actor网络、Critic网络和完整的Actor-Critic架构演示。

Author: sunsky
功能: 演示PPO网络架构的完整功能
使用方法: python examples/ppo_network_demo.py
"""

import sys
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import logging
from pathlib import Path
from typing import Dict, List, Tuple

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models import (
    PPOActor, 
    PPOCritic, 
    PPOActorCritic, 
    SharedFeatureExtractor,
    create_ppo_network
)
from src.models.ppo_networks import NetworkConfig
from src.models.network_utils import count_parameters, get_model_size

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 配置matplotlib中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def demo_network_config():
    """演示网络配置"""
    print("\n" + "="*60)
    print("1. PPO网络配置演示")
    print("="*60)
    
    # 基础配置
    basic_config = NetworkConfig()
    print("基础配置:")
    print(f"  状态维度: {basic_config.state_dim}")
    print(f"  连续动作维度: {basic_config.continuous_action_dim}")
    print(f"  离散动作维度: {basic_config.discrete_action_dims}")
    print(f"  隐藏层维度: {basic_config.hidden_dims}")
    print(f"  共享特征维度: {basic_config.shared_feature_dim}")
    
    # 自定义配置
    custom_config = NetworkConfig(
        state_dim=37,
        continuous_action_dim=5,
        discrete_action_dims=[4, 3, 3, 2],
        hidden_dims=[512, 1024, 512],
        activation='leaky_relu',
        use_batch_norm=True,
        use_residual=True,
        use_attention=True,
        dropout_rate=0.2
    )
    
    print("\n自定义配置:")
    print(f"  隐藏层维度: {custom_config.hidden_dims}")
    print(f"  激活函数: {custom_config.activation}")
    print(f"  使用批归一化: {custom_config.use_batch_norm}")
    print(f"  使用残差连接: {custom_config.use_residual}")
    print(f"  使用注意力机制: {custom_config.use_attention}")
    print(f"  Dropout比率: {custom_config.dropout_rate}")
    
    return basic_config, custom_config


def demo_shared_feature_extractor(config: NetworkConfig):
    """演示共享特征提取器"""
    print("\n" + "="*60)
    print("2. 共享特征提取器演示")
    print("="*60)
    
    # 创建特征提取器
    feature_extractor = SharedFeatureExtractor(config)
    
    print(f"特征提取器参数数量: {count_parameters(feature_extractor)}")
    print(f"特征提取器大小: {get_model_size(feature_extractor):.2f} MB")
    
    # 测试前向传播
    batch_size = 16
    state = torch.randn(batch_size, config.state_dim)
    
    print(f"\n输入状态形状: {state.shape}")
    
    with torch.no_grad():
        features = feature_extractor(state)
    
    print(f"输出特征形状: {features.shape}")
    print(f"特征统计:")
    print(f"  均值: {features.mean().item():.4f}")
    print(f"  标准差: {features.std().item():.4f}")
    print(f"  最小值: {features.min().item():.4f}")
    print(f"  最大值: {features.max().item():.4f}")
    
    return feature_extractor


def demo_actor_network(config: NetworkConfig, shared_features=None):
    """演示Actor网络"""
    print("\n" + "="*60)
    print("3. Actor网络演示")
    print("="*60)
    
    # 创建Actor网络
    actor = PPOActor(config, shared_features)
    
    print(f"Actor网络参数数量: {count_parameters(actor)}")
    print(f"Actor网络大小: {get_model_size(actor):.2f} MB")
    
    # 测试前向传播
    batch_size = 16
    state = torch.randn(batch_size, config.state_dim)
    
    print(f"\n输入状态形状: {state.shape}")
    
    with torch.no_grad():
        outputs = actor(state)
    
    print("Actor输出:")
    if 'continuous_mean' in outputs:
        print(f"  连续动作均值形状: {outputs['continuous_mean'].shape}")
        print(f"  连续动作标准差形状: {outputs['continuous_std'].shape}")
        print(f"  连续动作均值范围: [{outputs['continuous_mean'].min().item():.3f}, {outputs['continuous_mean'].max().item():.3f}]")
        print(f"  连续动作标准差范围: [{outputs['continuous_std'].min().item():.3f}, {outputs['continuous_std'].max().item():.3f}]")
    
    print(f"  离散动作logits数量: {len(outputs['discrete_logits'])}")
    for i, logits in enumerate(outputs['discrete_logits']):
        print(f"    离散动作{i}形状: {logits.shape}")
        print(f"    离散动作{i}概率分布: {torch.softmax(logits[0], dim=0).detach().numpy()}")
    
    # 测试动作采样
    print("\n动作采样测试:")
    with torch.no_grad():
        actions, log_probs = actor.get_action_and_log_prob(state)
    
    print(f"  连续动作形状: {actions['continuous'].shape}")
    print(f"  离散动作形状: {actions['discrete'].shape}")
    print(f"  对数概率形状: {log_probs.shape}")
    print(f"  对数概率统计: 均值={log_probs.mean().item():.3f}, 标准差={log_probs.std().item():.3f}")
    
    # 测试确定性策略
    print("\n确定性策略测试:")
    with torch.no_grad():
        det_actions, det_log_probs = actor.get_action_and_log_prob(state, deterministic=True)
    
    print(f"  确定性连续动作范围: [{det_actions['continuous'].min().item():.3f}, {det_actions['continuous'].max().item():.3f}]")
    print(f"  确定性离散动作: {det_actions['discrete'][0].detach().numpy()}")
    
    return actor


def demo_critic_network(config: NetworkConfig, shared_features=None):
    """演示Critic网络"""
    print("\n" + "="*60)
    print("4. Critic网络演示")
    print("="*60)
    
    # 创建Critic网络
    critic = PPOCritic(config, shared_features)
    
    print(f"Critic网络参数数量: {count_parameters(critic)}")
    print(f"Critic网络大小: {get_model_size(critic):.2f} MB")
    
    # 测试前向传播
    batch_size = 16
    state = torch.randn(batch_size, config.state_dim)
    
    print(f"\n输入状态形状: {state.shape}")
    
    with torch.no_grad():
        values = critic(state)
    
    print(f"状态价值形状: {values.shape}")
    print(f"状态价值统计:")
    print(f"  均值: {values.mean().item():.4f}")
    print(f"  标准差: {values.std().item():.4f}")
    print(f"  最小值: {values.min().item():.4f}")
    print(f"  最大值: {values.max().item():.4f}")
    
    return critic


def demo_actor_critic_network(config: NetworkConfig):
    """演示完整的Actor-Critic网络"""
    print("\n" + "="*60)
    print("5. Actor-Critic网络演示")
    print("="*60)
    
    # 创建完整网络
    ppo_net = PPOActorCritic(config)
    
    print(f"完整网络参数数量: {count_parameters(ppo_net)}")
    print(f"完整网络大小: {get_model_size(ppo_net):.2f} MB")
    
    # 分析网络结构
    actor_params = count_parameters(ppo_net.actor)
    critic_params = count_parameters(ppo_net.critic)
    shared_params = count_parameters(ppo_net.shared_features) if ppo_net.shared_features else 0
    
    print(f"\n网络结构分析:")
    print(f"  共享特征提取器参数: {shared_params}")
    print(f"  Actor网络参数: {actor_params}")
    print(f"  Critic网络参数: {critic_params}")
    print(f"  参数共享节省: {(actor_params + critic_params - count_parameters(ppo_net)) / count_parameters(ppo_net) * 100:.1f}%")
    
    # 测试完整前向传播
    batch_size = 16
    state = torch.randn(batch_size, config.state_dim)
    
    print(f"\n完整前向传播测试:")
    print(f"输入状态形状: {state.shape}")
    
    with torch.no_grad():
        actions, values, log_probs = ppo_net.get_action_and_value(state)
    
    print(f"输出:")
    print(f"  连续动作形状: {actions['continuous'].shape}")
    print(f"  离散动作形状: {actions['discrete'].shape}")
    print(f"  状态价值形状: {values.shape}")
    print(f"  对数概率形状: {log_probs.shape}")
    
    # 测试动作评估
    print(f"\n动作评估测试:")
    with torch.no_grad():
        eval_values, eval_log_probs, entropy = ppo_net.evaluate_actions(state, actions)
    
    print(f"  评估价值形状: {eval_values.shape}")
    print(f"  评估对数概率形状: {eval_log_probs.shape}")
    print(f"  熵形状: {entropy.shape}")
    
    # 验证一致性
    value_diff = torch.abs(values - eval_values).mean()
    log_prob_diff = torch.abs(log_probs - eval_log_probs).mean()
    
    print(f"  价值一致性检查: 差异={value_diff.item():.6f}")
    print(f"  对数概率一致性检查: 差异={log_prob_diff.item():.6f}")
    print(f"  熵统计: 均值={entropy.mean().item():.3f}, 标准差={entropy.std().item():.3f}")
    
    return ppo_net


def demo_network_comparison():
    """演示不同网络配置的对比"""
    print("\n" + "="*60)
    print("6. 网络配置对比演示")
    print("="*60)
    
    configs = {
        "小型网络": NetworkConfig(
            hidden_dims=[128, 256, 128],
            shared_feature_dim=128,
            use_batch_norm=False,
            dropout_rate=0.0
        ),
        "中型网络": NetworkConfig(
            hidden_dims=[256, 512, 256],
            shared_feature_dim=256,
            use_batch_norm=True,
            dropout_rate=0.1
        ),
        "大型网络": NetworkConfig(
            hidden_dims=[512, 1024, 512],
            shared_feature_dim=512,
            use_batch_norm=True,
            use_residual=True,
            dropout_rate=0.2
        ),
        "注意力网络": NetworkConfig(
            hidden_dims=[256, 512, 256],
            shared_feature_dim=256,
            use_batch_norm=True,
            use_attention=True,
            dropout_rate=0.1
        )
    }
    
    results = {}
    
    for name, config in configs.items():
        print(f"\n{name}:")
        
        # 创建网络
        ppo_net = PPOActorCritic(config)
        
        # 统计信息
        param_count = count_parameters(ppo_net)
        model_size = get_model_size(ppo_net)
        
        print(f"  参数数量: {param_count:,}")
        print(f"  模型大小: {model_size:.2f} MB")
        
        # 性能测试
        batch_size = 32
        state = torch.randn(batch_size, config.state_dim)
        
        # 前向传播时间测试
        import time
        
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start_time = time.time()
        
        with torch.no_grad():
            for _ in range(100):
                actions, values, log_probs = ppo_net.get_action_and_value(state)
        
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end_time = time.time()
        
        avg_time = (end_time - start_time) / 100 * 1000  # 转换为毫秒
        
        print(f"  平均前向传播时间: {avg_time:.2f} ms")
        
        results[name] = {
            'params': param_count,
            'size_mb': model_size,
            'time_ms': avg_time
        }
    
    return results


def demo_visualization(results: Dict):
    """可视化网络对比结果"""
    print("\n" + "="*60)
    print("7. 网络对比可视化")
    print("="*60)
    
    # 准备数据
    names = list(results.keys())
    params = [results[name]['params'] for name in names]
    sizes = [results[name]['size_mb'] for name in names]
    times = [results[name]['time_ms'] for name in names]
    
    # 创建图表
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('PPO网络架构对比', fontsize=16, fontweight='bold')
    
    # 参数数量对比
    bars1 = axes[0].bar(names, params, color='#8ECFC9')
    axes[0].set_title('参数数量对比', fontweight='bold')
    axes[0].set_ylabel('参数数量')
    axes[0].tick_params(axis='x', rotation=45)
    
    # 添加数值标签
    for bar, param in zip(bars1, params):
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{param:,}', ha='center', va='bottom')
    
    # 模型大小对比
    bars2 = axes[1].bar(names, sizes, color='#FFBE7A')
    axes[1].set_title('模型大小对比', fontweight='bold')
    axes[1].set_ylabel('模型大小 (MB)')
    axes[1].tick_params(axis='x', rotation=45)
    
    # 添加数值标签
    for bar, size in zip(bars2, sizes):
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{size:.1f}', ha='center', va='bottom')
    
    # 推理时间对比
    bars3 = axes[2].bar(names, times, color='#FA7F6F')
    axes[2].set_title('推理时间对比', fontweight='bold')
    axes[2].set_ylabel('平均时间 (ms)')
    axes[2].tick_params(axis='x', rotation=45)
    
    # 添加数值标签
    for bar, time_val in zip(bars3, times):
        height = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width()/2., height,
                    f'{time_val:.1f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    # 保存图表
    output_dir = project_root / 'reports'
    output_dir.mkdir(exist_ok=True)
    
    plt.savefig(output_dir / 'ppo_network_comparison.png', dpi=300, bbox_inches='tight')
    print(f"对比图表已保存到: {output_dir / 'ppo_network_comparison.png'}")
    
    # 显示图表
    plt.show()


def demo_gradient_flow():
    """演示梯度流测试"""
    print("\n" + "="*60)
    print("8. 梯度流测试")
    print("="*60)
    
    config = NetworkConfig(
        hidden_dims=[256, 512, 256],
        use_batch_norm=True,
        dropout_rate=0.1
    )
    
    ppo_net = PPOActorCritic(config)
    
    # 创建虚拟数据
    batch_size = 32
    state = torch.randn(batch_size, config.state_dim, requires_grad=True)
    
    # 前向传播
    actions, values, log_probs = ppo_net.get_action_and_value(state)
    
    # 计算虚拟损失
    value_loss = values.mean()
    policy_loss = -log_probs.mean()
    total_loss = value_loss + policy_loss
    
    print(f"虚拟损失:")
    print(f"  价值损失: {value_loss.item():.4f}")
    print(f"  策略损失: {policy_loss.item():.4f}")
    print(f"  总损失: {total_loss.item():.4f}")
    
    # 反向传播
    total_loss.backward()
    
    # 检查梯度
    grad_norms = []
    zero_grad_layers = []
    
    for name, param in ppo_net.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            grad_norms.append(grad_norm)
            
            if grad_norm < 1e-6:
                zero_grad_layers.append(name)
        else:
            zero_grad_layers.append(name)
    
    print(f"\n梯度统计:")
    print(f"  平均梯度范数: {np.mean(grad_norms):.6f}")
    print(f"  最大梯度范数: {np.max(grad_norms):.6f}")
    print(f"  最小梯度范数: {np.min(grad_norms):.6f}")
    
    if zero_grad_layers:
        print(f"  零梯度层数量: {len(zero_grad_layers)}")
        if len(zero_grad_layers) < 5:  # 只显示前几个
            print(f"  零梯度层: {zero_grad_layers}")
    else:
        print("  所有层都有有效梯度 ✓")
    
    # 梯度裁剪测试
    from src.models.network_utils import GradientClipping
    
    grad_clipper = GradientClipping(max_norm=1.0)
    grad_norm_before = torch.nn.utils.clip_grad_norm_(ppo_net.parameters(), float('inf'))
    grad_norm_after = grad_clipper(ppo_net)
    
    print(f"\n梯度裁剪:")
    print(f"  裁剪前梯度范数: {grad_norm_before:.6f}")
    print(f"  裁剪后梯度范数: {grad_norm_after:.6f}")


def main():
    """主函数"""
    print("PPO神经网络架构完整演示")
    print("基于PyTorch的Actor-Critic网络实现")
    
    try:
        # 1. 网络配置演示
        basic_config, custom_config = demo_network_config()
        
        # 2. 共享特征提取器演示
        shared_features = demo_shared_feature_extractor(basic_config)
        
        # 3. Actor网络演示
        actor = demo_actor_network(basic_config, shared_features)
        
        # 4. Critic网络演示
        critic = demo_critic_network(basic_config, shared_features)
        
        # 5. 完整Actor-Critic网络演示
        ppo_net = demo_actor_critic_network(basic_config)
        
        # 6. 网络配置对比
        comparison_results = demo_network_comparison()
        
        # 7. 可视化对比结果
        demo_visualization(comparison_results)
        
        # 8. 梯度流测试
        demo_gradient_flow()
        
        print("\n" + "="*60)
        print("演示完成总结")
        print("="*60)
        print("✓ 网络配置演示完成")
        print("✓ 共享特征提取器演示完成")
        print("✓ Actor网络演示完成")
        print("✓ Critic网络演示完成")
        print("✓ Actor-Critic网络演示完成")
        print("✓ 网络配置对比完成")
        print("✓ 可视化结果生成完成")
        print("✓ 梯度流测试完成")
        
        print(f"\n关键统计:")
        print(f"  基础网络参数数量: {count_parameters(ppo_net):,}")
        print(f"  基础网络大小: {get_model_size(ppo_net):.2f} MB")
        print(f"  支持状态维度: {basic_config.state_dim}")
        print(f"  支持连续动作维度: {basic_config.continuous_action_dim}")
        print(f"  支持离散动作维度: {basic_config.discrete_action_dims}")
        
    except Exception as e:
        logger.error(f"演示过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()