"""
强化学习环境演示脚本

展示如何使用基于22维学生数据的强化学习环境进行教育干预优化。
包含环境创建、基本交互、验证和可视化等功能。

Author: sunsky
功能: 演示完整的强化学习环境使用流程
使用方法: python examples/environment_demo.py
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import json
import logging
from pathlib import Path
from typing import Dict, Any

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.environment import StudentEnvironment, create_student_environment
from src.environment.env_validator import EnvironmentValidator

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 配置matplotlib中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def demo_basic_usage():
    """演示基本使用方法"""
    print("\n" + "="*60)
    print("1. 基本环境使用演示")
    print("="*60)
    
    # 创建环境
    config = {
        'data_path': str(project_root / 'data' / 'processed' / 'student_data_22d.csv'),
        'max_episode_steps': 50,  # 演示用较短episode
        'reward_config': {
            'weights': {
                'academic': 0.4,
                'health': 0.3,
                'balance': 0.2,
                'efficiency': 0.1
            }
        }
    }
    
    env = create_student_environment(**config)
    
    print(f"环境创建成功")
    print(f"观测空间: {env.observation_space}")
    print(f"动作空间: {env.action_space}")
    
    # 重置环境
    obs, info = env.reset(seed=42)
    print(f"\n初始观测形状: {obs.shape}")
    print(f"初始信息: {info}")
    
    # 运行一个episode
    episode_rewards = []
    episode_actions = []
    
    for step in range(10):
        # 采样随机动作
        action = env.action_space.sample()
        
        # 执行动作
        obs, reward, terminated, truncated, info = env.step(action)
        
        episode_rewards.append(reward)
        episode_actions.append(action)
        
        print(f"Step {step+1}: reward={reward:.3f}, terminated={terminated}, truncated={truncated}")
        print(f"  当前GPA: {info.get('current_gpa', 'N/A'):.3f}")
        print(f"  健康改善: {info.get('health_improvement', 'N/A'):.3f}")
        print(f"  学术进步: {info.get('academic_progress', 'N/A'):.3f}")
        
        if terminated or truncated:
            print(f"Episode结束于第{step+1}步")
            break
    
    # 显示episode统计
    stats = env.get_episode_statistics()
    print(f"\nEpisode统计:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.3f}")
        else:
            print(f"  {key}: {value}")
    
    env.close()
    return episode_rewards, episode_actions


def demo_action_effects():
    """演示不同动作的效果"""
    print("\n" + "="*60)
    print("2. 动作效果对比演示")
    print("="*60)
    
    config = {
        'data_path': str(project_root / 'data' / 'processed' / 'student_data_22d.csv'),
        'max_episode_steps': 20
    }
    
    env = create_student_environment(**config)
    
    # 定义不同类型的动作
    action_types = [
        {
            'name': '学习支持',
            'action': {
                'continuous': np.array([1.0, 0.0, 0.5, 0.0, 0.8]),  # 增加学习时间
                'discrete': np.array([0, 0, 2, 0])  # study_support, academic, high, normal
            }
        },
        {
            'name': '健康指导',
            'action': {
                'continuous': np.array([0.0, 1.0, 1.0, -0.5, 0.6]),  # 增加运动和睡眠
                'discrete': np.array([1, 1, 1, 0])  # health_guidance, health, medium, normal
            }
        },
        {
            'name': '时间优化',
            'action': {
                'continuous': np.array([0.5, 0.5, 0.5, 0.5, 0.4]),  # 平衡调整
                'discrete': np.array([2, 2, 1, 0])  # schedule_optimization, balance, medium, normal
            }
        },
        {
            'name': '资源推荐',
            'action': {
                'continuous': np.array([0.3, 0.0, 0.0, 0.2, 0.5]),  # 轻微学习调整
                'discrete': np.array([3, 0, 0, 0])  # resource_recommendation, academic, low, normal
            }
        }
    ]
    
    results = {}
    
    for action_type in action_types:
        print(f"\n测试动作类型: {action_type['name']}")
        
        # 重置到相同初始状态
        obs, info = env.reset(seed=42)
        initial_gpa = info['initial_gpa']
        
        # 执行多步相同动作
        rewards = []
        gpa_changes = []
        health_changes = []
        
        for step in range(5):
            obs, reward, terminated, truncated, info = env.step(action_type['action'])
            
            rewards.append(reward)
            gpa_changes.append(info.get('academic_progress', 0))
            health_changes.append(info.get('health_improvement', 0))
            
            if terminated or truncated:
                break
        
        results[action_type['name']] = {
            'avg_reward': np.mean(rewards),
            'total_reward': sum(rewards),
            'final_gpa_change': gpa_changes[-1] if gpa_changes else 0,
            'final_health_change': health_changes[-1] if health_changes else 0
        }
        
        print(f"  平均奖励: {results[action_type['name']]['avg_reward']:.3f}")
        print(f"  总奖励: {results[action_type['name']]['total_reward']:.3f}")
        print(f"  GPA变化: {results[action_type['name']]['final_gpa_change']:.3f}")
        print(f"  健康变化: {results[action_type['name']]['final_health_change']:.3f}")
    
    env.close()
    return results


def demo_environment_validation():
    """演示环境验证"""
    print("\n" + "="*60)
    print("3. 环境验证演示")
    print("="*60)
    
    # 创建环境
    config = {
        'data_path': str(project_root / 'data' / 'processed' / 'student_data_22d.csv'),
        'max_episode_steps': 30
    }
    
    env = create_student_environment(**config)
    
    # 创建验证器
    validator = EnvironmentValidator({
        'level': 'standard',  # 使用标准验证级别
        'max_test_episodes': 3
    })
    
    print("开始环境验证...")
    
    # 执行验证
    validation_summary = validator.validate_environment(env)
    
    # 打印验证报告
    validator.print_validation_report(validation_summary)
    
    env.close()
    return validation_summary


def demo_visualization():
    """演示结果可视化"""
    print("\n" + "="*60)
    print("4. 结果可视化演示")
    print("="*60)
    
    config = {
        'data_path': str(project_root / 'data' / 'processed' / 'student_data_22d.csv'),
        'max_episode_steps': 30
    }
    
    env = create_student_environment(**config)
    
    # 运行一个完整episode收集数据
    obs, info = env.reset(seed=42)
    
    episode_data = {
        'steps': [],
        'rewards': [],
        'gpa_values': [],
        'health_values': [],
        'cumulative_rewards': []
    }
    
    cumulative_reward = 0
    
    for step in range(25):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        cumulative_reward += reward
        
        episode_data['steps'].append(step + 1)
        episode_data['rewards'].append(reward)
        episode_data['gpa_values'].append(info.get('current_gpa', 0))
        episode_data['health_values'].append(info.get('health_improvement', 0))
        episode_data['cumulative_rewards'].append(cumulative_reward)
        
        if terminated or truncated:
            break
    
    # 创建可视化图表
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('强化学习环境演示结果', fontsize=16, fontweight='bold')
    
    # 1. 奖励变化
    axes[0, 0].plot(episode_data['steps'], episode_data['rewards'], 'b-', marker='o', linewidth=2)
    axes[0, 0].set_title('每步奖励变化', fontweight='bold')
    axes[0, 0].set_xlabel('步数')
    axes[0, 0].set_ylabel('奖励值')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
    
    # 2. 累积奖励
    axes[0, 1].plot(episode_data['steps'], episode_data['cumulative_rewards'], 'g-', marker='s', linewidth=2)
    axes[0, 1].set_title('累积奖励变化', fontweight='bold')
    axes[0, 1].set_xlabel('步数')
    axes[0, 1].set_ylabel('累积奖励')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. GPA变化
    axes[1, 0].plot(episode_data['steps'], episode_data['gpa_values'], 'r-', marker='^', linewidth=2)
    axes[1, 0].set_title('GPA变化趋势', fontweight='bold')
    axes[1, 0].set_xlabel('步数')
    axes[1, 0].set_ylabel('当前GPA')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim(0, 4)
    
    # 4. 健康改善
    axes[1, 1].plot(episode_data['steps'], episode_data['health_values'], 'm-', marker='d', linewidth=2)
    axes[1, 1].set_title('健康状态改善', fontweight='bold')
    axes[1, 1].set_xlabel('步数')
    axes[1, 1].set_ylabel('健康改善程度')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axhline(y=0, color='r', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    # 保存图表
    output_dir = project_root / 'reports'
    output_dir.mkdir(exist_ok=True)
    
    plt.savefig(output_dir / 'environment_demo_results.png', dpi=300, bbox_inches='tight')
    print(f"可视化结果已保存到: {output_dir / 'environment_demo_results.png'}")
    
    # 显示图表
    plt.show()
    
    env.close()
    return episode_data


def demo_multiple_students():
    """演示多个学生的环境表现"""
    print("\n" + "="*60)
    print("5. 多学生环境表现演示")
    print("="*60)
    
    config = {
        'data_path': str(project_root / 'data' / 'processed' / 'student_data_22d.csv'),
        'max_episode_steps': 20
    }
    
    env = create_student_environment(**config)
    
    # 测试多个不同的学生
    student_results = []
    
    for student_id in range(5):  # 测试5个学生
        print(f"\n测试学生 {student_id + 1}:")
        
        # 重置环境（会随机选择学生）
        obs, info = env.reset(seed=student_id)
        
        initial_gpa = info['initial_gpa']
        actual_student_id = info['student_id']
        
        print(f"  学生ID: {actual_student_id}")
        print(f"  初始GPA: {initial_gpa:.3f}")
        
        # 执行固定策略
        total_reward = 0
        final_gpa = initial_gpa
        
        # 使用平衡的干预策略
        balanced_action = {
            'continuous': np.array([0.3, 0.3, 0.3, 0.1, 0.5]),
            'discrete': np.array([2, 2, 1, 0])  # schedule_optimization, balance, medium
        }
        
        for step in range(15):
            obs, reward, terminated, truncated, info = env.step(balanced_action)
            
            total_reward += reward
            final_gpa = info.get('current_gpa', final_gpa)
            
            if terminated or truncated:
                break
        
        gpa_improvement = final_gpa - initial_gpa
        
        student_results.append({
            'student_id': actual_student_id,
            'initial_gpa': initial_gpa,
            'final_gpa': final_gpa,
            'gpa_improvement': gpa_improvement,
            'total_reward': total_reward
        })
        
        print(f"  最终GPA: {final_gpa:.3f}")
        print(f"  GPA提升: {gpa_improvement:.3f}")
        print(f"  总奖励: {total_reward:.3f}")
    
    # 统计分析
    improvements = [result['gpa_improvement'] for result in student_results]
    rewards = [result['total_reward'] for result in student_results]
    
    print(f"\n多学生统计分析:")
    print(f"  平均GPA提升: {np.mean(improvements):.3f} ± {np.std(improvements):.3f}")
    print(f"  平均总奖励: {np.mean(rewards):.3f} ± {np.std(rewards):.3f}")
    print(f"  最大GPA提升: {max(improvements):.3f}")
    print(f"  最小GPA提升: {min(improvements):.3f}")
    
    env.close()
    return student_results


def save_demo_results(results_data: Dict[str, Any]):
    """保存演示结果"""
    output_dir = project_root / 'reports'
    output_dir.mkdir(exist_ok=True)
    
    # 保存结果数据
    results_file = output_dir / 'environment_demo_results.json'
    
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"\n演示结果已保存到: {results_file}")


def main():
    """主函数"""
    print("强化学习环境完整演示")
    print("基于22维学生数据的教育干预优化环境")
    
    # 检查数据文件
    data_file = project_root / 'data' / 'processed' / 'student_data_22d.csv'
    if not data_file.exists():
        print(f"错误: 数据文件不存在 - {data_file}")
        print("请先运行数据融合脚本生成学生数据")
        return
    
    # 收集所有演示结果
    demo_results = {}
    
    try:
        # 1. 基本使用演示
        episode_rewards, episode_actions = demo_basic_usage()
        demo_results['basic_usage'] = {
            'episode_rewards': episode_rewards,
            'total_reward': sum(episode_rewards),
            'episode_length': len(episode_rewards)
        }
        
        # 2. 动作效果演示
        action_effects = demo_action_effects()
        demo_results['action_effects'] = action_effects
        
        # 3. 环境验证演示
        validation_summary = demo_environment_validation()
        demo_results['validation'] = validation_summary
        
        # 4. 可视化演示
        episode_data = demo_visualization()
        demo_results['visualization_data'] = episode_data
        
        # 5. 多学生演示
        student_results = demo_multiple_students()
        demo_results['multiple_students'] = student_results
        
        # 保存结果
        save_demo_results(demo_results)
        
        print("\n" + "="*60)
        print("演示完成总结")
        print("="*60)
        print("✓ 基本环境使用演示完成")
        print("✓ 动作效果对比演示完成")
        print("✓ 环境验证演示完成")
        print("✓ 结果可视化演示完成")
        print("✓ 多学生表现演示完成")
        print("✓ 演示结果已保存")
        
        # 显示关键统计
        print(f"\n关键统计:")
        print(f"  验证总体状态: {validation_summary['overall_status']}")
        print(f"  验证评分: {validation_summary['score']:.1f}/100")
        print(f"  最佳动作类型: {max(action_effects.items(), key=lambda x: x[1]['avg_reward'])[0]}")
        print(f"  平均episode长度: {demo_results['basic_usage']['episode_length']}")
        
    except Exception as e:
        logger.error(f"演示过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()