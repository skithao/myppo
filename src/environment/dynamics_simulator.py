"""
环境动态模拟器

负责根据教育干预动作更新学生状态，模拟真实的学生行为变化过程。
基于教育心理学和行为科学原理实现状态转换逻辑。

Author: sunsky
功能: 模拟学生状态在教育干预下的动态变化
TODO: 添加随机性和不确定性，实现更复杂的行为模型
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple
import logging
from dataclasses import dataclass
from enum import Enum
import random


class StateTransitionType(Enum):
    """状态转换类型枚举"""
    IMMEDIATE = "immediate"      # 即时效应
    GRADUAL = "gradual"         # 渐进效应
    DELAYED = "delayed"         # 延迟效应
    CUMULATIVE = "cumulative"   # 累积效应


@dataclass
class TransitionRule:
    """状态转换规则"""
    source_features: List[str]
    target_feature: str
    effect_type: StateTransitionType
    base_effect: float
    max_effect: float
    decay_rate: float = 0.1
    threshold: float = 0.0


class DynamicsSimulator:
    """
    环境动态模拟器
    
    负责：
    - 根据干预动作更新学生状态
    - 模拟状态间的相互影响关系
    - 添加适当的随机性和噪声
    - 实现状态变化的时间动态
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化动态模拟器
        
        Args:
            config: 配置字典，包含：
                - noise_level: 噪声水平
                - transition_rules: 状态转换规则
                - time_effects: 时间效应配置
        """
        self.config = config
        self.noise_level = config.get('noise_level', 0.1)
        self.enable_randomness = config.get('enable_randomness', True)
        
        # 状态转换规则
        self.transition_rules = self._initialize_transition_rules()
        
        # 特征相互影响矩阵
        self.influence_matrix = self._build_influence_matrix()
        
        # 时间效应配置
        self.time_effects = config.get('time_effects', {})
        
        # 累积效应记录
        self.cumulative_effects = {}
        self.effect_history = []
        
        # 随机数生成器
        self.rng = np.random.RandomState(config.get('random_seed', 42))
        
        # 日志
        self.logger = logging.getLogger(__name__)
    
    def _initialize_transition_rules(self) -> List[TransitionRule]:
        """初始化状态转换规则"""
        rules = [
            # 学习时间对学术表现的影响
            TransitionRule(
                source_features=['study_time'],
                target_feature='current_gpa',
                effect_type=StateTransitionType.GRADUAL,
                base_effect=0.05,
                max_effect=0.3,
                decay_rate=0.05
            ),
            
            # 睡眠对健康和学习的影响
            TransitionRule(
                source_features=['sleep_hours', 'sleep_quality'],
                target_feature='health_status_encoded',
                effect_type=StateTransitionType.IMMEDIATE,
                base_effect=0.1,
                max_effect=0.5
            ),
            
            TransitionRule(
                source_features=['sleep_hours'],
                target_feature='current_gpa',
                effect_type=StateTransitionType.DELAYED,
                base_effect=0.02,
                max_effect=0.15,
                decay_rate=0.03
            ),
            
            # 运动对健康的影响
            TransitionRule(
                source_features=['exercise_hours'],
                target_feature='health_status_encoded',
                effect_type=StateTransitionType.GRADUAL,
                base_effect=0.15,
                max_effect=0.4
            ),
            
            # 健康对学习效率的影响
            TransitionRule(
                source_features=['health_status_encoded'],
                target_feature='homework_completion',
                effect_type=StateTransitionType.IMMEDIATE,
                base_effect=0.05,
                max_effect=0.2
            ),
            
            # 出勤对学术表现的影响
            TransitionRule(
                source_features=['attendance_rate'],
                target_feature='current_gpa',
                effect_type=StateTransitionType.CUMULATIVE,
                base_effect=0.1,
                max_effect=0.4
            ),
            
            # 屏幕时间对睡眠质量的负面影响
            TransitionRule(
                source_features=['screen_time'],
                target_feature='sleep_quality',
                effect_type=StateTransitionType.IMMEDIATE,
                base_effect=-0.1,
                max_effect=-0.3
            ),
            
            # 社交时间对心理健康的正面影响
            TransitionRule(
                source_features=['social_time'],
                target_feature='health_status_encoded',
                effect_type=StateTransitionType.GRADUAL,
                base_effect=0.05,
                max_effect=0.2
            ),
            
            # 学习压力对健康的影响
            TransitionRule(
                source_features=['study_time', 'homework_completion'],
                target_feature='health_status_encoded',
                effect_type=StateTransitionType.DELAYED,
                base_effect=-0.02,
                max_effect=-0.15,
                threshold=8.0  # 学习时间超过8小时才有负面影响
            )
        ]
        
        return rules
    
    def _build_influence_matrix(self) -> Dict[str, Dict[str, float]]:
        """构建特征相互影响矩阵"""
        # 定义特征间的影响关系和强度
        influence_matrix = {
            'current_gpa': {
                'math_score': 0.3, 'reading_score': 0.3, 'writing_score': 0.3,
                'homework_completion': 0.2, 'attendance_rate': 0.2
            },
            'health_status_encoded': {
                'sleep_hours': 0.4, 'sleep_quality': 0.3, 'exercise_hours': 0.3,
                'medical_visits': -0.2, 'screen_time': -0.1
            },
            'sleep_quality': {
                'sleep_hours': 0.5, 'bedtime_hour': -0.2, 'screen_time': -0.3,
                'exercise_hours': 0.2
            },
            'homework_completion': {
                'study_time': 0.4, 'health_status_encoded': 0.2,
                'sleep_quality': 0.2, 'attendance_rate': 0.1
            },
            'attendance_rate': {
                'health_status_encoded': 0.3, 'sleep_quality': 0.2,
                'absence_days': -0.5
            }
        }
        
        return influence_matrix
    
    def update_state(self, 
                    current_state: Dict[str, float], 
                    action: Dict[str, Any], 
                    step: int) -> Dict[str, float]:
        """
        更新环境状态
        
        Args:
            current_state: 当前状态
            action: 执行的动作
            step: 当前步数
            
        Returns:
            更新后的状态
        """
        new_state = current_state.copy()
        
        # 1. 应用直接动作效果
        new_state = self._apply_direct_action_effects(new_state, action)
        
        # 2. 应用状态转换规则
        new_state = self._apply_transition_rules(new_state, step)
        
        # 3. 应用特征相互影响
        new_state = self._apply_feature_interactions(new_state)
        
        # 4. 应用时间效应
        new_state = self._apply_time_effects(new_state, step)
        
        # 5. 添加随机噪声
        if self.enable_randomness:
            new_state = self._add_noise(new_state)
        
        # 6. 应用约束和边界
        new_state = self._apply_constraints(new_state)
        
        # 7. 更新累积效应
        self._update_cumulative_effects(current_state, new_state, action)
        
        self.logger.debug(f"Step {step} 状态更新完成")
        
        return new_state
    
    def _apply_direct_action_effects(self, 
                                   state: Dict[str, float], 
                                   action: Dict[str, Any]) -> Dict[str, float]:
        """应用动作的直接效果"""
        new_state = state.copy()
        
        # 获取干预参数
        intervention_params = action.get('intervention_params', {})
        
        # 应用时间调整
        time_adjustments = {
            'study_time': intervention_params.get('study_time_delta', 0),
            'sleep_hours': intervention_params.get('sleep_time_delta', 0),
            'exercise_hours': intervention_params.get('exercise_time_delta', 0),
            'social_time': intervention_params.get('social_time_delta', 0)
        }
        
        for feature, delta in time_adjustments.items():
            if feature in new_state and abs(delta) > 0.01:  # 只应用显著变化
                new_state[feature] += delta
                self.logger.debug(f"直接调整 {feature}: {delta:+.2f}")
        
        # 应用干预类型特定效果
        intervention_type = action.get('intervention_type', '')
        
        if intervention_type == 'study_support':
            # 学习支持干预的直接效果
            new_state['homework_completion'] = min(1.0, new_state.get('homework_completion', 0.7) + 0.05)
            
        elif intervention_type == 'health_guidance':
            # 健康指导干预的直接效果
            new_state['sleep_quality'] = min(5, new_state.get('sleep_quality', 3) + 0.2)
            
        elif intervention_type == 'schedule_optimization':
            # 时间安排优化的直接效果
            # 优化作息时间
            current_bedtime = new_state.get('bedtime_hour', 23)
            if current_bedtime > 24:
                new_state['bedtime_hour'] = max(22, current_bedtime - 0.5)
            elif current_bedtime < 22:
                new_state['bedtime_hour'] = min(23, current_bedtime + 0.5)
                
        elif intervention_type == 'resource_recommendation':
            # 资源推荐的直接效果
            new_state['math_score'] = min(120, new_state.get('math_score', 60) + 1.0)
            new_state['reading_score'] = min(120, new_state.get('reading_score', 60) + 1.0)
            new_state['writing_score'] = min(120, new_state.get('writing_score', 60) + 1.0)
        
        return new_state
    
    def _apply_transition_rules(self, 
                              state: Dict[str, float], 
                              step: int) -> Dict[str, float]:
        """应用状态转换规则"""
        new_state = state.copy()
        
        for rule in self.transition_rules:
            # 计算源特征的影响
            source_values = []
            for feature in rule.source_features:
                if feature in state:
                    source_values.append(state[feature])
            
            if not source_values:
                continue
            
            # 计算基础影响强度
            if len(source_values) == 1:
                influence_strength = source_values[0]
            else:
                influence_strength = np.mean(source_values)  # 多特征取平均
            
            # 应用阈值检查
            if rule.threshold > 0 and influence_strength < rule.threshold:
                continue
            
            # 根据效应类型计算影响
            if rule.effect_type == StateTransitionType.IMMEDIATE:
                effect = rule.base_effect * self._normalize_influence(influence_strength)
                
            elif rule.effect_type == StateTransitionType.GRADUAL:
                # 渐进效应：随时间逐渐增强
                time_factor = min(1.0, step * 0.1)
                effect = rule.base_effect * time_factor * self._normalize_influence(influence_strength)
                
            elif rule.effect_type == StateTransitionType.DELAYED:
                # 延迟效应：需要一定时间才显现
                if step < 3:
                    effect = 0
                else:
                    delay_factor = min(1.0, (step - 3) * 0.2)
                    effect = rule.base_effect * delay_factor * self._normalize_influence(influence_strength)
                    
            elif rule.effect_type == StateTransitionType.CUMULATIVE:
                # 累积效应：效果随时间累积
                cumulative_key = f"{rule.target_feature}_cumulative"
                if cumulative_key not in self.cumulative_effects:
                    self.cumulative_effects[cumulative_key] = 0
                
                self.cumulative_effects[cumulative_key] += rule.base_effect * self._normalize_influence(influence_strength)
                effect = min(rule.max_effect, self.cumulative_effects[cumulative_key])
            else:
                effect = rule.base_effect
            
            # 限制效应大小
            effect = np.clip(effect, -abs(rule.max_effect), abs(rule.max_effect))
            
            # 应用效应到目标特征
            if rule.target_feature in new_state:
                new_state[rule.target_feature] += effect
                
                if abs(effect) > 0.01:  # 只记录显著变化
                    self.logger.debug(f"转换规则 {rule.target_feature}: {effect:+.3f}")
        
        return new_state
    
    def _normalize_influence(self, value: float) -> float:
        """标准化影响强度到合理范围"""
        # 使用tanh函数将影响强度映射到[-1, 1]范围
        return np.tanh(value / 5.0)  # 除以5进行缩放
    
    def _apply_feature_interactions(self, state: Dict[str, float]) -> Dict[str, float]:
        """应用特征间相互影响"""
        new_state = state.copy()
        
        for target_feature, influences in self.influence_matrix.items():
            if target_feature not in new_state:
                continue
            
            total_influence = 0
            for source_feature, weight in influences.items():
                if source_feature in state:
                    source_value = state[source_feature]
                    
                    # 标准化源特征值
                    if source_feature in ['current_gpa']:
                        normalized_value = (source_value - 2.5) / 1.5  # GPA标准化
                    elif source_feature in ['health_status_encoded']:
                        normalized_value = (source_value - 1.5) / 1.5  # 健康状态标准化
                    elif 'score' in source_feature:
                        normalized_value = (source_value - 60) / 30  # 分数标准化
                    elif 'rate' in source_feature or 'completion' in source_feature:
                        normalized_value = (source_value - 0.5) / 0.5  # 比率标准化
                    elif 'time' in source_feature or 'hours' in source_feature:
                        normalized_value = (source_value - 5) / 3  # 时间标准化
                    else:
                        normalized_value = source_value
                    
                    total_influence += weight * normalized_value
            
            # 应用影响（小幅调整）
            influence_effect = total_influence * 0.02  # 缩放因子
            new_state[target_feature] += influence_effect
            
            if abs(influence_effect) > 0.01:
                self.logger.debug(f"特征交互 {target_feature}: {influence_effect:+.3f}")
        
        return new_state
    
    def _apply_time_effects(self, state: Dict[str, float], step: int) -> Dict[str, float]:
        """应用时间效应"""
        new_state = state.copy()
        
        # 周期性效应（模拟一周的周期）
        week_progress = (step % 7) / 7.0
        
        # 周末效应（第6、7天）
        if step % 7 in [5, 6]:  # 周末
            new_state['social_time'] = new_state.get('social_time', 2) * 1.2  # 社交时间增加
            new_state['study_time'] = new_state.get('study_time', 6) * 0.8   # 学习时间减少
            new_state['sleep_hours'] = new_state.get('sleep_hours', 7) * 1.1  # 睡眠时间增加
        
        # 学期进度效应
        semester_progress = new_state.get('semester_progress', 0.5)
        
        # 期末压力效应（学期末期）
        if semester_progress > 0.8:
            stress_factor = (semester_progress - 0.8) / 0.2
            new_state['study_time'] = new_state.get('study_time', 6) * (1 + stress_factor * 0.3)
            new_state['sleep_hours'] = new_state.get('sleep_hours', 7) * (1 - stress_factor * 0.1)
            new_state['health_status_encoded'] = max(0, new_state.get('health_status_encoded', 2) - stress_factor * 0.5)
        
        # 适应性效应（长期干预的适应）
        if step > 20:
            adaptation_factor = min(0.2, (step - 20) * 0.01)
            # 某些效果会随时间减弱
            for feature in ['homework_completion', 'attendance_rate']:
                if feature in new_state:
                    current_value = new_state[feature]
                    baseline = 0.7 if feature == 'homework_completion' else 0.8
                    adapted_value = current_value - (current_value - baseline) * adaptation_factor
                    new_state[feature] = adapted_value
        
        return new_state
    
    def _add_noise(self, state: Dict[str, float]) -> Dict[str, float]:
        """添加随机噪声"""
        new_state = state.copy()
        
        for feature, value in new_state.items():
            # 根据特征类型确定噪声水平
            if 'score' in feature:
                noise_std = 2.0 * self.noise_level  # 分数噪声
            elif feature == 'current_gpa':
                noise_std = 0.05 * self.noise_level  # GPA噪声
            elif 'rate' in feature or 'completion' in feature:
                noise_std = 0.02 * self.noise_level  # 比率噪声
            elif 'time' in feature or 'hours' in feature:
                noise_std = 0.1 * self.noise_level   # 时间噪声
            elif 'quality' in feature:
                noise_std = 0.1 * self.noise_level   # 质量评分噪声
            else:
                noise_std = 0.05 * self.noise_level  # 默认噪声
            
            # 添加高斯噪声
            noise = self.rng.normal(0, noise_std)
            new_state[feature] += noise
        
        return new_state
    
    def _apply_constraints(self, state: Dict[str, float]) -> Dict[str, float]:
        """应用状态约束和边界"""
        new_state = state.copy()
        
        # 定义特征约束
        constraints = {
            # 学术分数约束
            'math_score': (0, 120),
            'reading_score': (0, 120),
            'writing_score': (0, 120),
            'current_gpa': (0, 4.0),
            
            # 比率约束
            'attendance_rate': (0, 1.0),
            'homework_completion': (0, 1.0),
            'semester_progress': (0, 1.0),
            
            # 时间约束
            'study_time': (0, 16),
            'sleep_hours': (3, 12),
            'exercise_hours': (0, 6),
            'social_time': (0, 8),
            'screen_time': (0, 8),
            
            # 评分约束
            'sleep_quality': (1, 5),
            'health_status_encoded': (0, 3),
            
            # 计数约束
            'medical_visits': (0, 20),
            'absence_days': (0, 30),
            
            # 时间点约束
            'bedtime_hour': (20, 26),
            'wakeup_hour': (5, 10),
            'day_of_week': (0, 6),
            'week_of_semester': (1, 18),
            
            # 编码特征约束
            'parental_education_encoded': (0, 2),
            'lunch_type_encoded': (0, 1)
        }
        
        # 应用约束
        for feature, (min_val, max_val) in constraints.items():
            if feature in new_state:
                new_state[feature] = np.clip(new_state[feature], min_val, max_val)
        
        # 特殊约束：总时间平衡
        total_active_time = (new_state.get('study_time', 6) + 
                           new_state.get('exercise_hours', 2) + 
                           new_state.get('social_time', 2) + 
                           new_state.get('screen_time', 2))
        
        if total_active_time > 16:  # 总活跃时间不超过16小时
            scale_factor = 16 / total_active_time
            new_state['study_time'] *= scale_factor
            new_state['exercise_hours'] *= scale_factor
            new_state['social_time'] *= scale_factor
            new_state['screen_time'] *= scale_factor
        
        # 睡眠时间与作息时间的一致性
        bedtime = new_state.get('bedtime_hour', 23)
        wakeup = new_state.get('wakeup_hour', 7)
        
        if bedtime > 24:
            bedtime -= 24
        
        calculated_sleep = (wakeup + 24 - bedtime) % 24
        actual_sleep = new_state.get('sleep_hours', 7)
        
        # 如果差异过大，调整睡眠时间
        if abs(calculated_sleep - actual_sleep) > 2:
            new_state['sleep_hours'] = calculated_sleep
        
        return new_state
    
    def _update_cumulative_effects(self, 
                                 previous_state: Dict[str, float],
                                 current_state: Dict[str, float],
                                 action: Dict[str, Any]):
        """更新累积效应记录"""
        
        # 记录状态变化
        state_changes = {}
        for feature in current_state:
            if feature in previous_state:
                change = current_state[feature] - previous_state[feature]
                if abs(change) > 0.001:  # 只记录显著变化
                    state_changes[feature] = change
        
        # 记录效应历史
        effect_record = {
            'step': len(self.effect_history),
            'action_type': action.get('intervention_type', 'unknown'),
            'state_changes': state_changes,
            'total_change_magnitude': sum(abs(v) for v in state_changes.values())
        }
        
        self.effect_history.append(effect_record)
        
        # 限制历史长度
        if len(self.effect_history) > 100:
            self.effect_history = self.effect_history[-100:]
    
    def get_dynamics_statistics(self) -> Dict[str, Any]:
        """获取动态统计信息"""
        if not self.effect_history:
            return {}
        
        # 计算变化统计
        total_changes = [record['total_change_magnitude'] for record in self.effect_history]
        
        # 按动作类型统计
        action_stats = {}
        for record in self.effect_history:
            action_type = record['action_type']
            if action_type not in action_stats:
                action_stats[action_type] = []
            action_stats[action_type].append(record['total_change_magnitude'])
        
        # 计算每种动作的平均效果
        action_effectiveness = {}
        for action_type, changes in action_stats.items():
            action_effectiveness[action_type] = {
                'mean_effect': float(np.mean(changes)),
                'std_effect': float(np.std(changes)),
                'count': len(changes)
            }
        
        return {
            'total_updates': len(self.effect_history),
            'mean_change_magnitude': float(np.mean(total_changes)),
            'std_change_magnitude': float(np.std(total_changes)),
            'max_change_magnitude': float(max(total_changes)),
            'action_effectiveness': action_effectiveness,
            'cumulative_effects_count': len(self.cumulative_effects)
        }
    
    def reset_dynamics(self):
        """重置动态状态"""
        self.cumulative_effects.clear()
        self.effect_history.clear()
        self.logger.info("动态模拟器状态已重置")


if __name__ == "__main__":
    # 测试动态模拟器
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # 创建测试配置
    config = {
        'noise_level': 0.1,
        'enable_randomness': True,
        'random_seed': 42
    }
    
    # 创建动态模拟器
    dynamics_simulator = DynamicsSimulator(config)
    
    # 创建测试状态
    test_state = {
        'current_gpa': 2.8,
        'health_status_encoded': 1,
        'math_score': 75.0,
        'reading_score': 70.0,
        'writing_score': 72.0,
        'attendance_rate': 0.8,
        'homework_completion': 0.7,
        'study_time': 6.0,
        'sleep_hours': 7.0,
        'sleep_quality': 3,
        'exercise_hours': 2.0,
        'social_time': 2.5,
        'screen_time': 2.0,
        'medical_visits': 1,
        'bedtime_hour': 23,
        'wakeup_hour': 7,
        'absence_days': 2,
        'day_of_week': 1,
        'week_of_semester': 10,
        'semester_progress': 0.6,
        'parental_education_encoded': 1,
        'lunch_type_encoded': 1
    }
    
    # 创建测试动作
    test_action = {
        'intervention_type': 'study_support',
        'focus_area': 'academic',
        'intensity_level': 'medium',
        'intervention_params': {
            'study_time_delta': 1.0,
            'sleep_time_delta': 0.5,
            'exercise_time_delta': 0.3
        }
    }
    
    print("=== 初始状态 ===")
    for key, value in test_state.items():
        print(f"{key}: {value}")
    
    # 模拟多步状态更新
    current_state = test_state.copy()
    
    for step in range(1, 6):
        print(f"\n=== Step {step} ===")
        
        # 更新状态
        new_state = dynamics_simulator.update_state(current_state, test_action, step)
        
        # 显示主要变化
        changes = {}
        for key in new_state:
            if key in current_state:
                change = new_state[key] - current_state[key]
                if abs(change) > 0.01:
                    changes[key] = change
        
        print("主要变化:")
        for key, change in changes.items():
            print(f"  {key}: {change:+.3f}")
        
        current_state = new_state
    
    # 显示统计信息
    stats = dynamics_simulator.get_dynamics_statistics()
    print(f"\n=== 动态统计 ===")
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"{key}:")
            for sub_key, sub_value in value.items():
                print(f"  {sub_key}: {sub_value}")
        else:
            print(f"{key}: {value}")
    
    print(f"\n=== 最终状态 ===")
    for key, value in current_state.items():
        if key in test_state:
            change = value - test_state[key]
            if abs(change) > 0.01:
                print(f"{key}: {test_state[key]:.3f} -> {value:.3f} ({change:+.3f})")