"""
学生行为优化强化学习环境

基于22维学生特征数据构建的强化学习环境，用于教育干预策略优化。
支持连续和离散动作空间，多维度奖励机制，符合OpenAI Gym接口规范。

Author: sunsky
功能: 实现学生行为优化的强化学习环境
TODO: 添加多智能体支持，优化奖励函数权重自适应
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, Any, List
import logging
from pathlib import Path
import json

from .state_manager import StateManager
from .action_processor import ActionProcessor  
from .reward_calculator import RewardCalculator
from .dynamics_simulator import DynamicsSimulator
from .env_validator import EnvironmentValidator


class StudentEnvironment(gym.Env):
    """
    学生行为优化强化学习环境
    
    基于22维学生特征构建的教育干预优化环境，支持：
    - 状态空间：22维标准化特征 + 历史状态信息
    - 动作空间：混合动作空间（连续+离散）
    - 奖励函数：多目标奖励机制（学术+健康+平衡+效率）
    - 环境动态：基于真实数据的学生行为模拟
    """
    
    metadata = {
        'render_modes': ['human', 'rgb_array'],
        'render_fps': 30
    }
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化学生环境
        
        Args:
            config: 环境配置字典，包含：
                - data_path: 学生数据文件路径
                - max_episode_steps: 最大步数（默认168小时=1周）
                - reward_weights: 奖励权重配置
                - action_config: 动作空间配置
                - state_config: 状态空间配置
        """
        super().__init__()
        
        # 基础配置
        self.config = config
        self.max_episode_steps = config.get('max_episode_steps', 168)  # 一周168小时
        self.current_step = 0
        self.episode_count = 0
        
        # 日志配置
        self.logger = logging.getLogger(__name__)
        
        # 数据加载与预处理
        self.data_path = config.get('data_path', 's:/xxq/PPO/myppo/data/processed/student_data_22d.csv')
        self._load_student_data()
        
        # 初始化核心组件
        self.state_manager = StateManager(config.get('state_config', {}))
        self.action_processor = ActionProcessor(config.get('action_config', {}))
        self.reward_calculator = RewardCalculator(config.get('reward_config', {}))
        self.dynamics_simulator = DynamicsSimulator(config.get('dynamics_config', {}))
        self.validator = EnvironmentValidator()
        
        # 定义观测空间和动作空间
        self._setup_spaces()
        
        # 环境状态
        self.current_state = None
        self.student_profile = None
        self.episode_history = []
        self.episode_rewards = []
        
    def _load_student_data(self):
        """加载并预处理学生数据"""
        try:
            self.student_data = pd.read_csv(self.data_path)
            self.logger.info(f"加载学生数据: {len(self.student_data)} 条记录")
            
            # 特征列定义（22维特征）
            self.feature_columns = [
                'math_score', 'reading_score', 'writing_score',  # 学术表现 (3维)
                'attendance_rate', 'homework_completion',        # 学习行为 (2维)
                'exercise_hours', 'social_time', 'study_time', 'screen_time',  # 时间分配 (4维)
                'sleep_hours', 'sleep_quality', 'medical_visits',  # 健康状态 (3维)
                'day_of_week', 'week_of_semester',               # 时间特征 (2维)
                'bedtime_hour', 'wakeup_hour', 'absence_days',   # 作息规律 (3维)
                'current_gpa', 'semester_progress'               # 学术进度 (2维)
            ]
            
            # 分类特征编码
            self._encode_categorical_features()
            
            # 数据统计信息
            self.feature_stats = self._compute_feature_statistics()
            
        except Exception as e:
            self.logger.error(f"数据加载失败: {e}")
            raise
    
    def _encode_categorical_features(self):
        """编码分类特征"""
        # health_status: poor=0, fair=1, good=2, excellent=3
        health_mapping = {'poor': 0, 'fair': 1, 'good': 2, 'excellent': 3}
        self.student_data['health_status_encoded'] = self.student_data['health_status'].map(health_mapping)
        
        # parental_education: high_school=0, bachelor=1, master=2
        edu_mapping = {'high_school': 0, 'bachelor': 1, 'master': 2}
        self.student_data['parental_education_encoded'] = self.student_data['parental_education'].map(edu_mapping)
        
        # lunch_type: free_reduced=0, standard=1
        lunch_mapping = {'free_reduced': 0, 'standard': 1}
        self.student_data['lunch_type_encoded'] = self.student_data['lunch_type'].map(lunch_mapping)
        
        # 更新特征列（替换分类特征）
        self.feature_columns = [col for col in self.feature_columns if col not in ['health_status', 'parental_education', 'lunch_type']]
        self.feature_columns.extend(['health_status_encoded', 'parental_education_encoded', 'lunch_type_encoded'])
        
    def _compute_feature_statistics(self) -> Dict[str, Dict[str, float]]:
        """计算特征统计信息用于标准化"""
        stats = {}
        for col in self.feature_columns:
            if col in self.student_data.columns:
                stats[col] = {
                    'mean': float(self.student_data[col].mean()),
                    'std': float(self.student_data[col].std()),
                    'min': float(self.student_data[col].min()),
                    'max': float(self.student_data[col].max())
                }
        return stats
    
    def _setup_spaces(self):
        """设置观测空间和动作空间"""
        # 观测空间：22维特征 + 历史状态信息
        state_dim = len(self.feature_columns)  # 22维基础特征
        history_dim = 5  # 历史5步状态
        total_state_dim = state_dim + history_dim * 3  # 当前状态 + 历史状态摘要
        
        # 观测空间：标准化后的连续值 [0, 1]
        self.observation_space = spaces.Box(
            low=0.0, 
            high=1.0, 
            shape=(total_state_dim,), 
            dtype=np.float32
        )
        
        # 动作空间：混合动作空间（连续+离散）
        self.action_space = spaces.Dict({
            # 连续动作：教育干预参数调整
            'continuous': spaces.Box(
                low=np.array([-1.0, -1.0, -1.0, -1.0, -1.0]),  # 5个连续参数
                high=np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
                dtype=np.float32
            ),
            # 离散动作：干预策略选择
            'discrete': spaces.MultiDiscrete([4, 3, 3, 2])  # 4种策略类型
        })
        
        self.logger.info(f"观测空间维度: {total_state_dim}")
        self.logger.info(f"动作空间: 连续5维 + 离散4维")
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        重置环境状态
        
        Args:
            seed: 随机种子
            options: 重置选项
            
        Returns:
            observation: 初始观测
            info: 环境信息
        """
        super().reset(seed=seed)
        
        # 重置环境状态
        self.current_step = 0
        self.episode_count += 1
        self.episode_history = []
        self.episode_rewards = []
        
        # 随机选择一个学生档案
        student_idx = self.np_random.integers(0, len(self.student_data))
        self.student_profile = self.student_data.iloc[student_idx].copy()
        
        # 初始化状态
        self.current_state = self.state_manager.initialize_state(self.student_profile)
        
        # 获取标准化观测
        observation = self.state_manager.get_observation(self.current_state, self.episode_history)
        
        # 环境信息
        info = {
            'student_id': int(self.student_profile['student_id']),
            'episode': self.episode_count,
            'step': self.current_step,
            'initial_gpa': float(self.student_profile['current_gpa']),
            'semester_progress': float(self.student_profile['semester_progress'])
        }
        
        self.logger.debug(f"环境重置 - Episode {self.episode_count}, Student {info['student_id']}")
        
        return observation, info
    
    def step(self, action: Dict[str, np.ndarray]) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        执行一步动作
        
        Args:
            action: 动作字典，包含continuous和discrete两部分
            
        Returns:
            observation: 新的观测
            reward: 奖励值
            terminated: 是否终止（达到目标）
            truncated: 是否截断（超时）
            info: 环境信息
        """
        # 验证动作有效性
        if not self.action_space.contains(action):
            raise ValueError(f"无效动作: {action}")
        
        # 处理动作
        processed_action = self.action_processor.process_action(action, self.current_state)
        
        # 记录当前状态（用于奖励计算）
        previous_state = self.current_state.copy()
        
        # 环境动态更新
        self.current_state = self.dynamics_simulator.update_state(
            self.current_state, processed_action, self.current_step
        )
        
        # 计算奖励
        reward = self.reward_calculator.calculate_reward(
            previous_state, processed_action, self.current_state, self.current_step
        )
        
        # 更新历史记录
        self.episode_history.append({
            'step': self.current_step,
            'state': previous_state.copy(),
            'action': processed_action.copy(),
            'reward': reward,
            'next_state': self.current_state.copy()
        })
        self.episode_rewards.append(reward)
        
        # 更新步数
        self.current_step += 1
        
        # 获取新观测
        observation = self.state_manager.get_observation(self.current_state, self.episode_history)
        
        # 判断终止条件
        terminated = self._check_termination()
        truncated = self.current_step >= self.max_episode_steps
        
        # 环境信息
        info = {
            'step': self.current_step,
            'reward': reward,
            'cumulative_reward': sum(self.episode_rewards),
            'current_gpa': float(self.current_state.get('current_gpa', 0)),
            'health_improvement': self._calculate_health_improvement(),
            'academic_progress': self._calculate_academic_progress(),
            'action_summary': self._summarize_action(processed_action)
        }
        
        # 记录重要事件
        if terminated:
            self.logger.info(f"Episode {self.episode_count} 终止 - 累积奖励: {info['cumulative_reward']:.3f}")
        elif truncated:
            self.logger.info(f"Episode {self.episode_count} 截断 - 累积奖励: {info['cumulative_reward']:.3f}")
        
        return observation, reward, terminated, truncated, info
    
    def _check_termination(self) -> bool:
        """检查是否达到终止条件"""
        # 终止条件：GPA显著提升或健康状态严重恶化
        current_gpa = self.current_state.get('current_gpa', 0)
        initial_gpa = self.student_profile['current_gpa']
        
        # GPA提升超过0.5则认为达到目标
        if current_gpa - initial_gpa > 0.5:
            return True
        
        # 健康状态恶化到极差
        if self.current_state.get('health_status_encoded', 2) == 0:  # poor health
            return True
            
        return False
    
    def _calculate_health_improvement(self) -> float:
        """计算健康改善程度"""
        if not self.episode_history:
            return 0.0
        
        initial_health = self.episode_history[0]['state'].get('health_status_encoded', 2)
        current_health = self.current_state.get('health_status_encoded', 2)
        
        return float(current_health - initial_health)
    
    def _calculate_academic_progress(self) -> float:
        """计算学术进步"""
        initial_gpa = self.student_profile['current_gpa']
        current_gpa = self.current_state.get('current_gpa', initial_gpa)
        
        return float(current_gpa - initial_gpa)
    
    def _summarize_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """总结动作信息"""
        continuous_params = action.get('continuous_params', {})
        
        # 计算干预强度
        if isinstance(continuous_params, dict):
            intensity_values = list(continuous_params.values())
            intervention_intensity = float(np.mean(np.abs(intensity_values))) if intensity_values else 0.0
        else:
            intervention_intensity = 0.0
        
        return {
            'intervention_intensity': intervention_intensity,
            'strategy_type': action.get('strategy_type', 'unknown'),
            'focus_area': action.get('focus_area', 'general')
        }
    
    def render(self, mode: str = 'human') -> Optional[np.ndarray]:
        """
        渲染环境状态
        
        Args:
            mode: 渲染模式 ('human' 或 'rgb_array')
            
        Returns:
            渲染结果（rgb_array模式下返回图像数组）
        """
        if mode == 'human':
            self._render_text()
        elif mode == 'rgb_array':
            return self._render_image()
        else:
            raise ValueError(f"不支持的渲染模式: {mode}")
    
    def _render_text(self):
        """文本模式渲染"""
        print(f"\n=== Episode {self.episode_count}, Step {self.current_step} ===")
        print(f"学生ID: {self.student_profile['student_id']}")
        print(f"当前GPA: {self.current_state.get('current_gpa', 0):.3f}")
        print(f"健康状态: {self.current_state.get('health_status_encoded', 0)}")
        print(f"累积奖励: {sum(self.episode_rewards):.3f}")
        
        if self.episode_rewards:
            print(f"最近奖励: {self.episode_rewards[-1]:.3f}")
    
    def _render_image(self) -> np.ndarray:
        """图像模式渲染"""
        # TODO: 实现图像渲染（状态可视化图表）
        # 返回占位符图像
        return np.zeros((400, 600, 3), dtype=np.uint8)
    
    def close(self):
        """关闭环境"""
        self.logger.info(f"环境关闭 - 总Episode数: {self.episode_count}")
    
    def get_episode_statistics(self) -> Dict[str, Any]:
        """获取当前Episode统计信息"""
        if not self.episode_history:
            return {}
        
        rewards = [h['reward'] for h in self.episode_history]
        
        return {
            'episode_length': len(self.episode_history),
            'total_reward': sum(rewards),
            'average_reward': np.mean(rewards),
            'reward_std': np.std(rewards),
            'max_reward': max(rewards),
            'min_reward': min(rewards),
            'final_gpa': float(self.current_state.get('current_gpa', 0)),
            'gpa_improvement': self._calculate_academic_progress(),
            'health_improvement': self._calculate_health_improvement()
        }
    
    def save_episode_data(self, filepath: str):
        """保存Episode数据"""
        episode_data = {
            'episode_id': self.episode_count,
            'student_profile': self.student_profile.to_dict(),
            'history': self.episode_history,
            'statistics': self.get_episode_statistics(),
            'config': self.config
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(episode_data, f, indent=2, ensure_ascii=False, default=str)
        
        self.logger.info(f"Episode数据已保存: {filepath}")


# 工厂函数
def create_student_environment(config_path: Optional[str] = None, **kwargs) -> StudentEnvironment:
    """
    创建学生环境实例
    
    Args:
        config_path: 配置文件路径
        **kwargs: 额外配置参数
        
    Returns:
        StudentEnvironment实例
    """
    # 默认配置
    default_config = {
        'data_path': 's:/xxq/PPO/myppo/data/processed/student_data_22d.csv',
        'max_episode_steps': 168,
        'reward_config': {
            'weights': {
                'academic': 0.4,
                'health': 0.3,
                'balance': 0.2,
                'efficiency': 0.1
            }
        },
        'action_config': {
            'intervention_types': ['study_support', 'health_guidance', 'schedule_optimization', 'resource_recommendation'],
            'intensity_range': [-1.0, 1.0]
        },
        'state_config': {
            'normalization': 'min_max',
            'history_length': 5
        }
    }
    
    # 加载配置文件
    if config_path and Path(config_path).exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            file_config = json.load(f)
        default_config.update(file_config)
    
    # 更新额外参数
    default_config.update(kwargs)
    
    return StudentEnvironment(default_config)


if __name__ == "__main__":
    # 测试环境
    logging.basicConfig(level=logging.INFO)
    
    # 创建环境
    env = create_student_environment()
    
    # 测试基本功能
    obs, info = env.reset(seed=42)
    print(f"初始观测形状: {obs.shape}")
    print(f"初始信息: {info}")
    
    # 执行几步随机动作
    for step in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step {step}: reward={reward:.3f}, terminated={terminated}, truncated={truncated}")
        
        if terminated or truncated:
            break
    
    # 显示统计信息
    stats = env.get_episode_statistics()
    print(f"Episode统计: {stats}")
    
    env.close()