"""
状态管理器

负责学生环境的状态标准化、历史状态管理和观测向量生成。
支持多种标准化方法和时序特征提取。

Author: sunsky
功能: 管理22维学生状态的标准化和历史信息
TODO: 添加动态标准化和异常状态检测
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from collections import deque
import logging


class StateManager:
    """
    状态管理器
    
    负责：
    - 状态向量的标准化处理
    - 历史状态信息的维护
    - 观测向量的生成和格式化
    - 状态有效性验证
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化状态管理器
        
        Args:
            config: 配置字典，包含：
                - normalization: 标准化方法 ('min_max', 'z_score', 'robust')
                - history_length: 历史状态长度
                - feature_weights: 特征权重
        """
        self.config = config
        self.normalization_method = config.get('normalization', 'min_max')
        self.history_length = config.get('history_length', 5)
        self.feature_weights = config.get('feature_weights', {})
        
        # 特征定义（22维）
        self.feature_names = [
            # 学术表现 (3维)
            'math_score', 'reading_score', 'writing_score',
            # 学习行为 (2维)  
            'attendance_rate', 'homework_completion',
            # 时间分配 (4维)
            'exercise_hours', 'social_time', 'study_time', 'screen_time',
            # 健康状态 (3维)
            'sleep_hours', 'sleep_quality', 'medical_visits',
            # 时间特征 (2维)
            'day_of_week', 'week_of_semester',
            # 作息规律 (3维)
            'bedtime_hour', 'wakeup_hour', 'absence_days',
            # 学术进度 (2维)
            'current_gpa', 'semester_progress',
            # 编码后的分类特征 (3维)
            'health_status_encoded', 'parental_education_encoded', 'lunch_type_encoded'
        ]
        
        # 特征分组
        self.feature_groups = {
            'academic': ['math_score', 'reading_score', 'writing_score', 'current_gpa'],
            'behavior': ['attendance_rate', 'homework_completion', 'absence_days'],
            'time_allocation': ['exercise_hours', 'social_time', 'study_time', 'screen_time'],
            'health': ['sleep_hours', 'sleep_quality', 'medical_visits', 'health_status_encoded'],
            'temporal': ['day_of_week', 'week_of_semester', 'semester_progress'],
            'schedule': ['bedtime_hour', 'wakeup_hour'],
            'background': ['parental_education_encoded', 'lunch_type_encoded']
        }
        
        # 特征范围定义（用于标准化）
        self.feature_ranges = {
            # 学术分数 (0-120)
            'math_score': (0, 120), 'reading_score': (0, 120), 'writing_score': (0, 120),
            # 比率特征 (0-1)
            'attendance_rate': (0, 1), 'homework_completion': (0, 1), 'semester_progress': (0, 1),
            # 时间特征 (小时)
            'exercise_hours': (0, 8), 'social_time': (0, 8), 'study_time': (0, 12), 'screen_time': (0, 8),
            'sleep_hours': (3, 12), 'bedtime_hour': (20, 26), 'wakeup_hour': (5, 10),
            # 计数特征
            'sleep_quality': (1, 5), 'medical_visits': (0, 10), 'absence_days': (0, 20),
            # 时间周期
            'day_of_week': (0, 6), 'week_of_semester': (1, 18),
            # GPA
            'current_gpa': (0, 4),
            # 编码特征
            'health_status_encoded': (0, 3), 'parental_education_encoded': (0, 2), 'lunch_type_encoded': (0, 1)
        }
        
        # 历史状态缓存
        self.state_history = deque(maxlen=self.history_length)
        
        # 日志
        self.logger = logging.getLogger(__name__)
        
    def initialize_state(self, student_profile: pd.Series) -> Dict[str, float]:
        """
        从学生档案初始化状态
        
        Args:
            student_profile: 学生档案数据
            
        Returns:
            初始化的状态字典
        """
        state = {}
        
        # 提取22维特征
        for feature in self.feature_names:
            if feature in student_profile:
                state[feature] = float(student_profile[feature])
            else:
                # 使用默认值
                state[feature] = self._get_default_value(feature)
                self.logger.warning(f"特征 {feature} 缺失，使用默认值: {state[feature]}")
        
        # 清空历史状态
        self.state_history.clear()
        
        # 验证状态有效性
        if not self.validate_state(state):
            raise ValueError(f"无效的初始状态: {state}")
        
        self.logger.debug(f"初始化状态完成，特征数: {len(state)}")
        return state
    
    def _get_default_value(self, feature: str) -> float:
        """获取特征的默认值"""
        defaults = {
            # 学术分数默认值
            'math_score': 60.0, 'reading_score': 60.0, 'writing_score': 60.0,
            # 比率默认值
            'attendance_rate': 0.8, 'homework_completion': 0.7, 'semester_progress': 0.5,
            # 时间分配默认值
            'exercise_hours': 2.0, 'social_time': 2.0, 'study_time': 6.0, 'screen_time': 2.0,
            'sleep_hours': 7.0, 'bedtime_hour': 23.0, 'wakeup_hour': 7.0,
            # 计数默认值
            'sleep_quality': 3, 'medical_visits': 1, 'absence_days': 2,
            # 时间默认值
            'day_of_week': 1, 'week_of_semester': 9,
            # GPA默认值
            'current_gpa': 2.5,
            # 编码特征默认值
            'health_status_encoded': 2, 'parental_education_encoded': 1, 'lunch_type_encoded': 1
        }
        return defaults.get(feature, 0.0)
    
    def normalize_state(self, state: Dict[str, float]) -> np.ndarray:
        """
        标准化状态向量
        
        Args:
            state: 原始状态字典
            
        Returns:
            标准化后的状态向量 [0, 1]
        """
        normalized_values = []
        
        for feature in self.feature_names:
            value = state.get(feature, self._get_default_value(feature))
            
            if self.normalization_method == 'min_max':
                normalized_value = self._min_max_normalize(value, feature)
            elif self.normalization_method == 'z_score':
                normalized_value = self._z_score_normalize(value, feature)
            elif self.normalization_method == 'robust':
                normalized_value = self._robust_normalize(value, feature)
            else:
                normalized_value = self._min_max_normalize(value, feature)
            
            # 确保在[0, 1]范围内
            normalized_value = np.clip(normalized_value, 0.0, 1.0)
            normalized_values.append(normalized_value)
        
        return np.array(normalized_values, dtype=np.float32)
    
    def _min_max_normalize(self, value: float, feature: str) -> float:
        """Min-Max标准化"""
        min_val, max_val = self.feature_ranges.get(feature, (0, 1))
        if max_val == min_val:
            return 0.5  # 避免除零
        return (value - min_val) / (max_val - min_val)
    
    def _z_score_normalize(self, value: float, feature: str) -> float:
        """Z-Score标准化（转换为[0,1]）"""
        # 使用预定义的均值和标准差
        feature_stats = {
            'math_score': (70, 20), 'reading_score': (70, 20), 'writing_score': (70, 20),
            'current_gpa': (2.8, 0.5), 'sleep_hours': (7.5, 1.5),
            'study_time': (6, 2), 'exercise_hours': (2.5, 1)
        }
        
        if feature in feature_stats:
            mean, std = feature_stats[feature]
            z_score = (value - mean) / std
            # 转换为[0, 1]范围（假设3个标准差覆盖99.7%数据）
            return (z_score + 3) / 6
        else:
            # 回退到min-max
            return self._min_max_normalize(value, feature)
    
    def _robust_normalize(self, value: float, feature: str) -> float:
        """鲁棒标准化（基于中位数和IQR）"""
        # 简化实现，实际应用中需要从数据计算
        return self._min_max_normalize(value, feature)
    
    def denormalize_state(self, normalized_state: np.ndarray) -> Dict[str, float]:
        """
        反标准化状态向量
        
        Args:
            normalized_state: 标准化状态向量
            
        Returns:
            原始状态字典
        """
        state = {}
        
        for i, feature in enumerate(self.feature_names):
            if i < len(normalized_state):
                normalized_value = normalized_state[i]
                
                if self.normalization_method == 'min_max':
                    min_val, max_val = self.feature_ranges.get(feature, (0, 1))
                    original_value = normalized_value * (max_val - min_val) + min_val
                else:
                    # 其他方法的反标准化
                    original_value = normalized_value
                
                state[feature] = float(original_value)
        
        return state
    
    def get_observation(self, current_state: Dict[str, float], episode_history: List[Dict]) -> np.ndarray:
        """
        生成观测向量
        
        Args:
            current_state: 当前状态
            episode_history: Episode历史记录
            
        Returns:
            观测向量（包含当前状态+历史特征）
        """
        # 标准化当前状态
        current_obs = self.normalize_state(current_state)
        
        # 提取历史特征
        history_features = self._extract_history_features(episode_history)
        
        # 合并观测向量
        observation = np.concatenate([current_obs, history_features])
        
        return observation.astype(np.float32)
    
    def _extract_history_features(self, episode_history: List[Dict]) -> np.ndarray:
        """
        从Episode历史中提取特征
        
        Args:
            episode_history: Episode历史记录
            
        Returns:
            历史特征向量
        """
        if not episode_history:
            # 没有历史时返回零向量
            return np.zeros(15, dtype=np.float32)  # 15维历史特征
        
        # 提取最近几步的关键指标
        recent_steps = episode_history[-min(5, len(episode_history)):]
        
        # 计算历史统计特征
        rewards = [step['reward'] for step in recent_steps]
        gpa_changes = []
        health_changes = []
        
        for step in recent_steps:
            if 'state' in step and 'next_state' in step:
                gpa_change = step['next_state'].get('current_gpa', 0) - step['state'].get('current_gpa', 0)
                health_change = step['next_state'].get('health_status_encoded', 0) - step['state'].get('health_status_encoded', 0)
                gpa_changes.append(gpa_change)
                health_changes.append(health_change)
        
        # 构建历史特征向量 (15维)
        history_features = [
            # 奖励统计 (5维)
            np.mean(rewards) if rewards else 0.0,
            np.std(rewards) if len(rewards) > 1 else 0.0,
            max(rewards) if rewards else 0.0,
            min(rewards) if rewards else 0.0,
            sum(rewards) if rewards else 0.0,
            
            # GPA变化统计 (5维)
            np.mean(gpa_changes) if gpa_changes else 0.0,
            np.std(gpa_changes) if len(gpa_changes) > 1 else 0.0,
            max(gpa_changes) if gpa_changes else 0.0,
            min(gpa_changes) if gpa_changes else 0.0,
            sum(gpa_changes) if gpa_changes else 0.0,
            
            # 健康变化统计 (5维)
            np.mean(health_changes) if health_changes else 0.0,
            np.std(health_changes) if len(health_changes) > 1 else 0.0,
            max(health_changes) if health_changes else 0.0,
            min(health_changes) if health_changes else 0.0,
            sum(health_changes) if health_changes else 0.0
        ]
        
        # 标准化历史特征到[0, 1]
        history_features = np.array(history_features, dtype=np.float32)
        
        # 简单的标准化（将特征映射到合理范围）
        history_features = np.tanh(history_features) * 0.5 + 0.5  # tanh映射到[-1,1]再转到[0,1]
        
        return history_features
    
    def validate_state(self, state: Dict[str, float]) -> bool:
        """
        验证状态有效性
        
        Args:
            state: 状态字典
            
        Returns:
            是否有效
        """
        # 检查必需特征
        for feature in self.feature_names:
            if feature not in state:
                self.logger.error(f"缺失特征: {feature}")
                return False
            
            value = state[feature]
            
            # 检查数值有效性
            if not isinstance(value, (int, float)) or np.isnan(value) or np.isinf(value):
                self.logger.error(f"特征 {feature} 值无效: {value}")
                return False
            
            # 检查范围有效性
            if feature in self.feature_ranges:
                min_val, max_val = self.feature_ranges[feature]
                if not (min_val <= value <= max_val * 1.2):  # 允许20%超出范围
                    self.logger.warning(f"特征 {feature} 值超出范围: {value} (期望: {min_val}-{max_val})")
        
        return True
    
    def get_state_summary(self, state: Dict[str, float]) -> Dict[str, Any]:
        """
        获取状态摘要信息
        
        Args:
            state: 状态字典
            
        Returns:
            状态摘要
        """
        summary = {}
        
        # 按组计算特征统计
        for group_name, features in self.feature_groups.items():
            group_values = [state.get(f, 0) for f in features if f in state]
            if group_values:
                summary[group_name] = {
                    'mean': float(np.mean(group_values)),
                    'std': float(np.std(group_values)),
                    'min': float(min(group_values)),
                    'max': float(max(group_values))
                }
        
        # 关键指标
        summary['key_metrics'] = {
            'gpa': state.get('current_gpa', 0),
            'health': state.get('health_status_encoded', 0),
            'attendance': state.get('attendance_rate', 0),
            'study_time': state.get('study_time', 0)
        }
        
        return summary
    
    def update_feature_ranges(self, new_data: pd.DataFrame):
        """
        根据新数据更新特征范围
        
        Args:
            new_data: 新的数据样本
        """
        for feature in self.feature_names:
            if feature in new_data.columns:
                min_val = float(new_data[feature].min())
                max_val = float(new_data[feature].max())
                
                # 更新范围（保留一定余量）
                margin = (max_val - min_val) * 0.1
                self.feature_ranges[feature] = (min_val - margin, max_val + margin)
        
        self.logger.info("特征范围已更新")


if __name__ == "__main__":
    # 测试状态管理器
    import pandas as pd
    
    # 创建测试配置
    config = {
        'normalization': 'min_max',
        'history_length': 5
    }
    
    # 创建状态管理器
    state_manager = StateManager(config)
    
    # 创建测试学生档案
    test_profile = pd.Series({
        'student_id': 1,
        'math_score': 75.0,
        'reading_score': 80.0,
        'writing_score': 70.0,
        'attendance_rate': 0.85,
        'homework_completion': 0.9,
        'exercise_hours': 2.5,
        'social_time': 3.0,
        'study_time': 6.5,
        'screen_time': 2.0,
        'sleep_hours': 7.5,
        'sleep_quality': 4,
        'medical_visits': 1,
        'day_of_week': 1,
        'week_of_semester': 10,
        'bedtime_hour': 23,
        'wakeup_hour': 7,
        'absence_days': 2,
        'current_gpa': 3.2,
        'semester_progress': 0.6,
        'health_status_encoded': 2,
        'parental_education_encoded': 1,
        'lunch_type_encoded': 1
    })
    
    # 测试状态初始化
    state = state_manager.initialize_state(test_profile)
    print(f"初始状态特征数: {len(state)}")
    
    # 测试状态标准化
    normalized = state_manager.normalize_state(state)
    print(f"标准化状态形状: {normalized.shape}")
    print(f"标准化状态范围: [{normalized.min():.3f}, {normalized.max():.3f}]")
    
    # 测试观测生成
    observation = state_manager.get_observation(state, [])
    print(f"观测向量形状: {observation.shape}")
    
    # 测试状态验证
    is_valid = state_manager.validate_state(state)
    print(f"状态有效性: {is_valid}")
    
    # 测试状态摘要
    summary = state_manager.get_state_summary(state)
    print(f"状态摘要: {summary['key_metrics']}")