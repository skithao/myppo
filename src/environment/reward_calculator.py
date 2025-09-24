"""
奖励计算器

实现多维度奖励机制，结合短期即时反馈和长期阶段性评估。
支持学术表现、健康状态、生活平衡和学习效率的综合评估。

Author: sunsky
功能: 计算强化学习环境的多目标奖励函数
TODO: 添加自适应权重调整和个性化奖励机制
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple
import logging
from dataclasses import dataclass
from enum import Enum


class RewardComponent(Enum):
    """奖励组件枚举"""
    ACADEMIC = "academic"           # 学术表现奖励
    HEALTH = "health"              # 健康状态奖励
    BALANCE = "balance"            # 生活平衡奖励
    EFFICIENCY = "efficiency"      # 学习效率奖励
    SUSTAINABILITY = "sustainability"  # 可持续性奖励
    SAFETY = "safety"              # 安全性奖励


@dataclass
class RewardWeights:
    """奖励权重配置"""
    academic: float = 0.4
    health: float = 0.3
    balance: float = 0.2
    efficiency: float = 0.1
    sustainability: float = 0.05
    safety: float = 0.05


@dataclass
class RewardResult:
    """奖励计算结果"""
    total_reward: float
    component_rewards: Dict[str, float]
    component_weights: Dict[str, float]
    bonus_penalties: Dict[str, float]
    explanation: str


class RewardCalculator:
    """
    奖励计算器
    
    实现多维度奖励机制：
    - 学术奖励：基于GPA提升、课程完成度、学习目标达成
    - 健康奖励：基于睡眠质量、运动频率、压力管理
    - 平衡奖励：基于时间分配合理性、生活满意度
    - 效率奖励：基于单位时间学习效果、资源利用率
    - 可持续奖励：基于长期行为模式的稳定性
    - 安全奖励：避免极端干预的惩罚机制
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化奖励计算器
        
        Args:
            config: 配置字典，包含：
                - weights: 各组件权重
                - reward_range: 奖励范围
                - bonus_thresholds: 奖励阈值
                - penalty_factors: 惩罚因子
        """
        self.config = config
        
        # 奖励权重配置
        weights_config = config.get('weights', {})
        self.weights = RewardWeights(
            academic=weights_config.get('academic', 0.4),
            health=weights_config.get('health', 0.3),
            balance=weights_config.get('balance', 0.2),
            efficiency=weights_config.get('efficiency', 0.1),
            sustainability=weights_config.get('sustainability', 0.05),
            safety=weights_config.get('safety', 0.05)
        )
        
        # 奖励范围
        self.reward_range = config.get('reward_range', [-10.0, 10.0])
        
        # 奖励阈值配置
        self.bonus_thresholds = config.get('bonus_thresholds', {
            'gpa_improvement': 0.2,      # GPA提升阈值
            'health_improvement': 1,      # 健康改善阈值
            'balance_score': 0.8,        # 平衡分数阈值
            'efficiency_gain': 0.15      # 效率提升阈值
        })
        
        # 惩罚因子
        self.penalty_factors = config.get('penalty_factors', {
            'extreme_behavior': -5.0,    # 极端行为惩罚
            'inconsistency': -2.0,       # 不一致性惩罚
            'health_decline': -3.0,      # 健康下降惩罚
            'overwork': -2.5,           # 过度工作惩罚
            'underwork': -1.5           # 工作不足惩罚
        })
        
        # 历史记录（用于长期奖励计算）
        self.reward_history = []
        self.state_history = []
        
        # 基准值（用于相对奖励计算）
        self.baseline_metrics = {
            'gpa': 2.5,
            'health_score': 2.0,
            'balance_score': 0.6,
            'efficiency_score': 0.7
        }
        
        # 日志
        self.logger = logging.getLogger(__name__)
    
    def calculate_reward(self, 
                        previous_state: Dict[str, float],
                        action: Dict[str, Any],
                        current_state: Dict[str, float],
                        step: int) -> float:
        """
        计算综合奖励
        
        Args:
            previous_state: 前一状态
            action: 执行的动作
            current_state: 当前状态
            step: 当前步数
            
        Returns:
            总奖励值
        """
        # 计算各组件奖励
        academic_reward = self._calculate_academic_reward(previous_state, current_state)
        health_reward = self._calculate_health_reward(previous_state, current_state)
        balance_reward = self._calculate_balance_reward(previous_state, current_state)
        efficiency_reward = self._calculate_efficiency_reward(previous_state, current_state, action)
        sustainability_reward = self._calculate_sustainability_reward(current_state, step)
        safety_reward = self._calculate_safety_reward(action, current_state)
        
        # 组件奖励字典
        component_rewards = {
            'academic': academic_reward,
            'health': health_reward,
            'balance': balance_reward,
            'efficiency': efficiency_reward,
            'sustainability': sustainability_reward,
            'safety': safety_reward
        }
        
        # 计算加权总奖励
        total_reward = (
            academic_reward * self.weights.academic +
            health_reward * self.weights.health +
            balance_reward * self.weights.balance +
            efficiency_reward * self.weights.efficiency +
            sustainability_reward * self.weights.sustainability +
            safety_reward * self.weights.safety
        )
        
        # 计算奖励和惩罚
        bonus_penalties = self._calculate_bonus_penalties(
            previous_state, current_state, action, component_rewards
        )
        
        # 应用奖励和惩罚
        for bonus_type, value in bonus_penalties.items():
            total_reward += value
        
        # 时间衰减（长期奖励）
        if step > 0:
            time_decay_factor = self._calculate_time_decay(step)
            total_reward *= time_decay_factor
        
        # 限制奖励范围
        total_reward = np.clip(total_reward, self.reward_range[0], self.reward_range[1])
        
        # 记录历史
        self._update_history(current_state, total_reward, component_rewards)
        
        # 生成奖励解释
        explanation = self._generate_reward_explanation(
            component_rewards, bonus_penalties, total_reward
        )
        
        self.logger.debug(f"Step {step} 奖励计算: {total_reward:.3f} - {explanation}")
        
        return float(total_reward)
    
    def _calculate_academic_reward(self, 
                                 previous_state: Dict[str, float], 
                                 current_state: Dict[str, float]) -> float:
        """计算学术表现奖励"""
        
        # GPA变化
        prev_gpa = previous_state.get('current_gpa', 2.5)
        curr_gpa = current_state.get('current_gpa', 2.5)
        gpa_change = curr_gpa - prev_gpa
        
        # 出勤率变化
        prev_attendance = previous_state.get('attendance_rate', 0.8)
        curr_attendance = current_state.get('attendance_rate', 0.8)
        attendance_change = curr_attendance - prev_attendance
        
        # 作业完成率变化
        prev_homework = previous_state.get('homework_completion', 0.7)
        curr_homework = current_state.get('homework_completion', 0.7)
        homework_change = curr_homework - prev_homework
        
        # 学术分数变化（数学、阅读、写作）
        academic_scores_change = 0
        for subject in ['math_score', 'reading_score', 'writing_score']:
            prev_score = previous_state.get(subject, 60)
            curr_score = current_state.get(subject, 60)
            academic_scores_change += (curr_score - prev_score) / 100.0  # 标准化到[0,1]
        
        # 综合学术奖励
        academic_reward = (
            gpa_change * 5.0 +                    # GPA变化权重最高
            attendance_change * 3.0 +             # 出勤率变化
            homework_change * 2.0 +               # 作业完成率变化
            academic_scores_change * 1.0          # 学科分数变化
        )
        
        # 绝对表现奖励（避免只关注变化）
        if curr_gpa >= 3.5:
            academic_reward += 1.0  # 高GPA奖励
        elif curr_gpa <= 2.0:
            academic_reward -= 1.0  # 低GPA惩罚
        
        return float(academic_reward)
    
    def _calculate_health_reward(self, 
                               previous_state: Dict[str, float], 
                               current_state: Dict[str, float]) -> float:
        """计算健康状态奖励"""
        
        # 健康状态变化
        prev_health = previous_state.get('health_status_encoded', 2)
        curr_health = current_state.get('health_status_encoded', 2)
        health_change = curr_health - prev_health
        
        # 睡眠质量变化
        prev_sleep_quality = previous_state.get('sleep_quality', 3)
        curr_sleep_quality = current_state.get('sleep_quality', 3)
        sleep_quality_change = curr_sleep_quality - prev_sleep_quality
        
        # 睡眠时间变化（理想睡眠时间7-9小时）
        prev_sleep_hours = previous_state.get('sleep_hours', 7)
        curr_sleep_hours = current_state.get('sleep_hours', 7)
        
        # 睡眠时间奖励（接近理想范围给予奖励）
        ideal_sleep_reward = 0
        if 7 <= curr_sleep_hours <= 9:
            ideal_sleep_reward = 1.0
        elif 6 <= curr_sleep_hours < 7 or 9 < curr_sleep_hours <= 10:
            ideal_sleep_reward = 0.5
        else:
            ideal_sleep_reward = -0.5
        
        # 运动时间变化
        prev_exercise = previous_state.get('exercise_hours', 2)
        curr_exercise = current_state.get('exercise_hours', 2)
        exercise_change = curr_exercise - prev_exercise
        
        # 理想运动时间奖励（1-3小时）
        ideal_exercise_reward = 0
        if 1 <= curr_exercise <= 3:
            ideal_exercise_reward = 0.5
        elif curr_exercise > 3:
            ideal_exercise_reward = 0.2  # 过度运动轻微奖励
        else:
            ideal_exercise_reward = -0.3  # 缺乏运动惩罚
        
        # 医疗访问变化（减少为好）
        prev_medical = previous_state.get('medical_visits', 1)
        curr_medical = current_state.get('medical_visits', 1)
        medical_change = prev_medical - curr_medical  # 减少为正奖励
        
        # 综合健康奖励
        health_reward = (
            health_change * 2.0 +                 # 健康状态变化
            sleep_quality_change * 1.5 +          # 睡眠质量变化
            ideal_sleep_reward * 1.0 +            # 理想睡眠时间
            exercise_change * 1.0 +               # 运动时间变化
            ideal_exercise_reward * 0.8 +         # 理想运动时间
            medical_change * 0.5                  # 医疗访问减少
        )
        
        return float(health_reward)
    
    def _calculate_balance_reward(self, 
                                previous_state: Dict[str, float], 
                                current_state: Dict[str, float]) -> float:
        """计算生活平衡奖励"""
        
        # 时间分配平衡度计算
        study_time = current_state.get('study_time', 6)
        exercise_time = current_state.get('exercise_hours', 2)
        social_time = current_state.get('social_time', 2)
        screen_time = current_state.get('screen_time', 2)
        sleep_time = current_state.get('sleep_hours', 7)
        
        # 总活跃时间（除睡眠外）
        total_active_time = study_time + exercise_time + social_time + screen_time
        
        if total_active_time > 0:
            # 计算各活动时间比例
            study_ratio = study_time / total_active_time
            exercise_ratio = exercise_time / total_active_time
            social_ratio = social_time / total_active_time
            screen_ratio = screen_time / total_active_time
            
            # 理想比例（可调整）
            ideal_ratios = {
                'study': 0.5,    # 50%学习时间
                'exercise': 0.15, # 15%运动时间
                'social': 0.2,   # 20%社交时间
                'screen': 0.15   # 15%屏幕时间
            }
            
            # 计算与理想比例的偏差
            study_deviation = abs(study_ratio - ideal_ratios['study'])
            exercise_deviation = abs(exercise_ratio - ideal_ratios['exercise'])
            social_deviation = abs(social_ratio - ideal_ratios['social'])
            screen_deviation = abs(screen_ratio - ideal_ratios['screen'])
            
            # 平衡分数（偏差越小分数越高）
            balance_score = 1.0 - (study_deviation + exercise_deviation + 
                                 social_deviation + screen_deviation) / 4.0
            
            balance_score = max(0, balance_score)  # 确保非负
        else:
            balance_score = 0
        
        # 作息规律奖励
        bedtime = current_state.get('bedtime_hour', 23)
        wakeup = current_state.get('wakeup_hour', 7)
        
        # 理想作息时间奖励
        schedule_reward = 0
        if 22 <= bedtime <= 24 and 6 <= wakeup <= 8:
            schedule_reward = 0.5
        elif 21 <= bedtime <= 25 and 5 <= wakeup <= 9:
            schedule_reward = 0.2
        else:
            schedule_reward = -0.3
        
        # 缺勤天数惩罚
        absence_days = current_state.get('absence_days', 0)
        absence_penalty = -absence_days * 0.1
        
        # 综合平衡奖励
        balance_reward = (
            balance_score * 3.0 +      # 时间分配平衡
            schedule_reward * 1.0 +    # 作息规律
            absence_penalty            # 缺勤惩罚
        )
        
        return float(balance_reward)
    
    def _calculate_efficiency_reward(self, 
                                   previous_state: Dict[str, float],
                                   current_state: Dict[str, float],
                                   action: Dict[str, Any]) -> float:
        """计算学习效率奖励"""
        
        # 学习时间效率（GPA提升/学习时间）
        study_time = current_state.get('study_time', 6)
        prev_gpa = previous_state.get('current_gpa', 2.5)
        curr_gpa = current_state.get('current_gpa', 2.5)
        gpa_change = curr_gpa - prev_gpa
        
        if study_time > 0 and gpa_change > 0:
            learning_efficiency = gpa_change / study_time
        else:
            learning_efficiency = 0
        
        # 作业完成效率
        homework_completion = current_state.get('homework_completion', 0.7)
        homework_efficiency = homework_completion / max(study_time, 1.0)
        
        # 出勤效率（出勤率/总时间投入）
        attendance_rate = current_state.get('attendance_rate', 0.8)
        total_academic_time = study_time + current_state.get('social_time', 2) * 0.3  # 部分社交时间也算学术相关
        attendance_efficiency = attendance_rate / max(total_academic_time, 1.0)
        
        # 干预效果效率（动作带来的改善程度）
        intervention_efficiency = 0
        if 'expected_effects' in action:
            expected_gpa_change = action['expected_effects'].get('gpa_change', 0)
            expected_health_change = action['expected_effects'].get('health_change', 0)
            
            # 实际效果与预期效果的匹配度
            actual_health_change = (current_state.get('health_status_encoded', 2) - 
                                  previous_state.get('health_status_encoded', 2))
            
            if expected_gpa_change != 0:
                gpa_efficiency = min(gpa_change / expected_gpa_change, 2.0) if expected_gpa_change > 0 else 0
            else:
                gpa_efficiency = 0
            
            if expected_health_change != 0:
                health_efficiency = min(actual_health_change / expected_health_change, 2.0) if expected_health_change > 0 else 0
            else:
                health_efficiency = 0
            
            intervention_efficiency = (gpa_efficiency + health_efficiency) / 2.0
        
        # 综合效率奖励
        efficiency_reward = (
            learning_efficiency * 5.0 +       # 学习效率权重最高
            homework_efficiency * 2.0 +       # 作业效率
            attendance_efficiency * 1.5 +     # 出勤效率
            intervention_efficiency * 1.0     # 干预效率
        )
        
        return float(efficiency_reward)
    
    def _calculate_sustainability_reward(self, 
                                       current_state: Dict[str, float], 
                                       step: int) -> float:
        """计算可持续性奖励"""
        
        if len(self.state_history) < 3:  # 需要足够历史数据
            return 0.0
        
        # 计算状态稳定性（方差越小越稳定）
        recent_states = self.state_history[-3:]  # 最近3步
        
        # 关键指标的稳定性
        gpa_values = [state.get('current_gpa', 2.5) for state in recent_states]
        health_values = [state.get('health_status_encoded', 2) for state in recent_states]
        sleep_values = [state.get('sleep_hours', 7) for state in recent_states]
        
        # 计算稳定性分数（标准差越小越稳定）
        gpa_stability = 1.0 / (1.0 + np.std(gpa_values))
        health_stability = 1.0 / (1.0 + np.std(health_values))
        sleep_stability = 1.0 / (1.0 + np.std(sleep_values))
        
        # 趋势一致性（是否朝着好的方向持续改善）
        gpa_trend = np.polyfit(range(len(gpa_values)), gpa_values, 1)[0] if len(gpa_values) > 1 else 0
        health_trend = np.polyfit(range(len(health_values)), health_values, 1)[0] if len(health_values) > 1 else 0
        
        # 正向趋势奖励
        trend_reward = 0
        if gpa_trend > 0:
            trend_reward += gpa_trend * 2.0
        if health_trend > 0:
            trend_reward += health_trend * 1.0
        
        # 长期一致性（避免大幅波动）
        consistency_reward = (gpa_stability + health_stability + sleep_stability) / 3.0
        
        # 综合可持续性奖励
        sustainability_reward = (
            consistency_reward * 1.5 +    # 一致性奖励
            trend_reward * 1.0            # 趋势奖励
        )
        
        return float(sustainability_reward)
    
    def _calculate_safety_reward(self, 
                               action: Dict[str, Any], 
                               current_state: Dict[str, float]) -> float:
        """计算安全性奖励（避免极端干预）"""
        
        safety_reward = 0.0
        
        # 检查极端时间调整
        intervention_params = action.get('intervention_params', {})
        
        # 学习时间调整安全检查
        study_delta = abs(intervention_params.get('study_time_delta', 0))
        if study_delta > 3.0:  # 超过3小时调整视为极端
            safety_reward += self.penalty_factors['extreme_behavior'] * (study_delta - 3.0) / 3.0
        
        # 睡眠时间调整安全检查
        sleep_delta = abs(intervention_params.get('sleep_time_delta', 0))
        if sleep_delta > 2.0:  # 超过2小时调整视为极端
            safety_reward += self.penalty_factors['extreme_behavior'] * (sleep_delta - 2.0) / 2.0
        
        # 检查健康状态恶化
        current_health = current_state.get('health_status_encoded', 2)
        if current_health == 0:  # 健康状态为poor
            safety_reward += self.penalty_factors['health_decline']
        
        # 检查过度工作
        study_time = current_state.get('study_time', 6)
        sleep_time = current_state.get('sleep_hours', 7)
        
        if study_time > 10:  # 学习时间超过10小时
            safety_reward += self.penalty_factors['overwork'] * (study_time - 10) / 5.0
        
        if sleep_time < 6:  # 睡眠时间少于6小时
            safety_reward += self.penalty_factors['health_decline'] * (6 - sleep_time) / 2.0
        
        # 检查工作不足
        if study_time < 3:  # 学习时间少于3小时
            safety_reward += self.penalty_factors['underwork'] * (3 - study_time) / 3.0
        
        return float(safety_reward)
    
    def _calculate_bonus_penalties(self, 
                                 previous_state: Dict[str, float],
                                 current_state: Dict[str, float],
                                 action: Dict[str, Any],
                                 component_rewards: Dict[str, float]) -> Dict[str, float]:
        """计算额外奖励和惩罚"""
        
        bonus_penalties = {}
        
        # GPA显著提升奖励
        gpa_change = current_state.get('current_gpa', 2.5) - previous_state.get('current_gpa', 2.5)
        if gpa_change >= self.bonus_thresholds['gpa_improvement']:
            bonus_penalties['gpa_breakthrough'] = 2.0
        
        # 健康显著改善奖励
        health_change = (current_state.get('health_status_encoded', 2) - 
                        previous_state.get('health_status_encoded', 2))
        if health_change >= self.bonus_thresholds['health_improvement']:
            bonus_penalties['health_breakthrough'] = 1.5
        
        # 完美平衡奖励
        if component_rewards['balance'] > self.bonus_thresholds['balance_score']:
            bonus_penalties['perfect_balance'] = 1.0
        
        # 高效率奖励
        if component_rewards['efficiency'] > self.bonus_thresholds['efficiency_gain']:
            bonus_penalties['high_efficiency'] = 1.0
        
        # 一致性检查
        if len(self.reward_history) >= 3:
            recent_rewards = self.reward_history[-3:]
            reward_std = np.std(recent_rewards)
            if reward_std > 2.0:  # 奖励波动过大
                bonus_penalties['inconsistency'] = self.penalty_factors['inconsistency']
        
        return bonus_penalties
    
    def _calculate_time_decay(self, step: int) -> float:
        """计算时间衰减因子"""
        # 早期步骤给予更高权重，鼓励快速改善
        if step <= 10:
            return 1.2  # 前10步奖励放大
        elif step <= 50:
            return 1.0  # 中期正常奖励
        else:
            return 0.9  # 后期奖励略微衰减
    
    def _update_history(self, 
                       current_state: Dict[str, float], 
                       reward: float, 
                       component_rewards: Dict[str, float]):
        """更新历史记录"""
        self.state_history.append(current_state.copy())
        self.reward_history.append(reward)
        
        # 限制历史长度
        max_history = 100
        if len(self.state_history) > max_history:
            self.state_history = self.state_history[-max_history:]
        if len(self.reward_history) > max_history:
            self.reward_history = self.reward_history[-max_history:]
    
    def _generate_reward_explanation(self, 
                                   component_rewards: Dict[str, float],
                                   bonus_penalties: Dict[str, float],
                                   total_reward: float) -> str:
        """生成奖励解释"""
        
        explanations = []
        
        # 主要组件贡献
        for component, reward in component_rewards.items():
            if abs(reward) > 0.1:  # 只显示显著贡献
                explanations.append(f"{component}:{reward:+.2f}")
        
        # 奖励惩罚
        for bonus_type, value in bonus_penalties.items():
            if abs(value) > 0.1:
                explanations.append(f"{bonus_type}:{value:+.2f}")
        
        explanation = " | ".join(explanations) if explanations else "无显著变化"
        
        return f"总奖励:{total_reward:.3f} ({explanation})"
    
    def get_reward_statistics(self) -> Dict[str, Any]:
        """获取奖励统计信息"""
        if not self.reward_history:
            return {}
        
        rewards = np.array(self.reward_history)
        
        return {
            'total_episodes': len(self.reward_history),
            'mean_reward': float(np.mean(rewards)),
            'std_reward': float(np.std(rewards)),
            'max_reward': float(np.max(rewards)),
            'min_reward': float(np.min(rewards)),
            'recent_trend': float(np.polyfit(range(len(rewards)), rewards, 1)[0]) if len(rewards) > 1 else 0,
            'stability_score': float(1.0 / (1.0 + np.std(rewards[-10:]))) if len(rewards) >= 10 else 0
        }
    
    def reset_history(self):
        """重置历史记录"""
        self.reward_history.clear()
        self.state_history.clear()
        self.logger.info("奖励历史已重置")
    
    def update_weights(self, new_weights: Dict[str, float]):
        """更新奖励权重"""
        for component, weight in new_weights.items():
            if hasattr(self.weights, component):
                setattr(self.weights, component, weight)
        
        self.logger.info(f"奖励权重已更新: {new_weights}")


if __name__ == "__main__":
    # 测试奖励计算器
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # 创建测试配置
    config = {
        'weights': {
            'academic': 0.4,
            'health': 0.3,
            'balance': 0.2,
            'efficiency': 0.1
        },
        'reward_range': [-10.0, 10.0],
        'bonus_thresholds': {
            'gpa_improvement': 0.2,
            'health_improvement': 1,
            'balance_score': 0.8,
            'efficiency_gain': 0.15
        }
    }
    
    # 创建奖励计算器
    reward_calculator = RewardCalculator(config)
    
    # 创建测试状态
    previous_state = {
        'current_gpa': 2.8,
        'health_status_encoded': 1,
        'attendance_rate': 0.8,
        'homework_completion': 0.7,
        'study_time': 6.0,
        'sleep_hours': 7.0,
        'exercise_hours': 2.0,
        'social_time': 2.5,
        'screen_time': 2.0,
        'sleep_quality': 3,
        'medical_visits': 1,
        'bedtime_hour': 23,
        'wakeup_hour': 7,
        'absence_days': 2
    }
    
    current_state = previous_state.copy()
    current_state.update({
        'current_gpa': 3.0,  # GPA提升
        'health_status_encoded': 2,  # 健康改善
        'study_time': 7.0,  # 学习时间增加
        'sleep_hours': 8.0,  # 睡眠时间增加
        'sleep_quality': 4,  # 睡眠质量提升
        'attendance_rate': 0.85  # 出勤率提升
    })
    
    # 创建测试动作
    test_action = {
        'intervention_type': 'study_support',
        'intervention_params': {
            'study_time_delta': 1.0,
            'sleep_time_delta': 1.0
        },
        'expected_effects': {
            'gpa_change': 0.2,
            'health_change': 1.0
        }
    }
    
    # 计算奖励
    reward = reward_calculator.calculate_reward(
        previous_state, test_action, current_state, step=1
    )
    
    print(f"计算奖励: {reward:.3f}")
    
    # 获取统计信息
    stats = reward_calculator.get_reward_statistics()
    print(f"奖励统计: {stats}")
    
    # 测试多步奖励
    for step in range(2, 6):
        # 模拟状态变化
        current_state['current_gpa'] += 0.05
        current_state['health_status_encoded'] = min(3, current_state['health_status_encoded'] + 0.2)
        
        reward = reward_calculator.calculate_reward(
            previous_state, test_action, current_state, step
        )
        print(f"Step {step} 奖励: {reward:.3f}")
        
        previous_state = current_state.copy()
    
    # 最终统计
    final_stats = reward_calculator.get_reward_statistics()
    print(f"最终统计: {final_stats}")