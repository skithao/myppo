"""
动作处理器

负责处理强化学习环境中的混合动作空间，将抽象动作转换为具体的教育干预参数。
支持连续和离散动作的组合处理。

Author: sunsky
功能: 处理教育干预动作的参数化和执行策略
TODO: 添加动作约束检查和自适应参数调整
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple
import logging
from enum import Enum


class InterventionType(Enum):
    """教育干预类型枚举"""
    STUDY_SUPPORT = 0      # 学习支持
    HEALTH_GUIDANCE = 1    # 健康指导  
    SCHEDULE_OPTIMIZATION = 2  # 时间安排优化
    RESOURCE_RECOMMENDATION = 3  # 资源推荐


class FocusArea(Enum):
    """干预重点领域枚举"""
    ACADEMIC = 0    # 学术表现
    HEALTH = 1      # 健康状态
    BALANCE = 2     # 生活平衡


class IntensityLevel(Enum):
    """干预强度等级枚举"""
    LOW = 0      # 低强度
    MEDIUM = 1   # 中等强度
    HIGH = 2     # 高强度


class ActionProcessor:
    """
    动作处理器
    
    负责：
    - 解析混合动作空间（连续+离散）
    - 将抽象动作转换为具体干预参数
    - 验证动作的有效性和安全性
    - 生成动作执行计划
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化动作处理器
        
        Args:
            config: 配置字典，包含：
                - intervention_types: 支持的干预类型
                - intensity_range: 强度参数范围
                - safety_constraints: 安全约束
        """
        self.config = config
        self.intervention_types = config.get('intervention_types', [
            'study_support', 'health_guidance', 'schedule_optimization', 'resource_recommendation'
        ])
        self.intensity_range = config.get('intensity_range', [-1.0, 1.0])
        self.safety_constraints = config.get('safety_constraints', {})
        
        # 动作参数映射
        self.continuous_params = [
            'study_time_adjustment',    # 学习时间调整 [-1, 1]
            'exercise_time_adjustment', # 运动时间调整 [-1, 1] 
            'sleep_schedule_adjustment', # 睡眠时间调整 [-1, 1]
            'social_time_adjustment',   # 社交时间调整 [-1, 1]
            'intervention_intensity'    # 干预强度 [-1, 1]
        ]
        
        self.discrete_params = [
            'intervention_type',    # 干预类型 [0, 1, 2, 3]
            'focus_area',          # 重点领域 [0, 1, 2]
            'intensity_level',     # 强度等级 [0, 1, 2]
            'urgency_flag'         # 紧急标志 [0, 1]
        ]
        
        # 干预策略模板
        self.intervention_templates = self._initialize_intervention_templates()
        
        # 日志
        self.logger = logging.getLogger(__name__)
    
    def _initialize_intervention_templates(self) -> Dict[str, Dict]:
        """初始化干预策略模板"""
        return {
            'study_support': {
                'description': '学习支持干预',
                'parameters': {
                    'study_time_multiplier': (0.8, 1.5),      # 学习时间调整倍数
                    'difficulty_adjustment': (-0.3, 0.3),      # 难度调整
                    'resource_allocation': (0.5, 2.0),        # 资源分配权重
                    'feedback_frequency': (0.5, 3.0)          # 反馈频率倍数
                },
                'constraints': {
                    'max_study_time': 10.0,    # 最大学习时间（小时）
                    'min_rest_time': 1.0       # 最小休息时间（小时）
                }
            },
            'health_guidance': {
                'description': '健康指导干预',
                'parameters': {
                    'exercise_time_multiplier': (0.5, 2.0),   # 运动时间调整倍数
                    'sleep_time_adjustment': (-1.0, 2.0),     # 睡眠时间调整（小时）
                    'screen_time_reduction': (0.0, 0.5),      # 屏幕时间减少比例
                    'health_monitoring': (1.0, 3.0)           # 健康监控强度
                },
                'constraints': {
                    'min_sleep_time': 6.0,     # 最小睡眠时间（小时）
                    'max_exercise_time': 4.0   # 最大运动时间（小时）
                }
            },
            'schedule_optimization': {
                'description': '时间安排优化',
                'parameters': {
                    'schedule_flexibility': (0.1, 0.9),       # 时间安排灵活性
                    'priority_rebalancing': (-0.5, 0.5),      # 优先级重新平衡
                    'break_frequency': (0.5, 2.0),            # 休息频率调整
                    'task_batching': (0.0, 1.0)               # 任务批处理程度
                },
                'constraints': {
                    'total_active_time': 16.0,  # 总活跃时间（小时）
                    'min_break_duration': 0.25  # 最小休息时长（小时）
                }
            },
            'resource_recommendation': {
                'description': '资源推荐干预',
                'parameters': {
                    'resource_diversity': (0.3, 1.0),         # 资源多样性
                    'difficulty_matching': (0.5, 1.0),        # 难度匹配度
                    'personalization': (0.2, 1.0),            # 个性化程度
                    'recommendation_frequency': (0.5, 2.0)     # 推荐频率
                },
                'constraints': {
                    'max_resources_per_session': 5,    # 每次最大推荐资源数
                    'min_quality_threshold': 0.7       # 最小质量阈值
                }
            }
        }
    
    def process_action(self, action: Dict[str, np.ndarray], current_state: Dict[str, float]) -> Dict[str, Any]:
        """
        处理动作，转换为具体干预参数
        
        Args:
            action: 原始动作字典 {'continuous': array, 'discrete': array}
            current_state: 当前环境状态
            
        Returns:
            处理后的动作参数字典
        """
        # 解析动作组件
        continuous_actions = action.get('continuous', np.zeros(5))
        discrete_actions = action.get('discrete', np.zeros(4, dtype=int))
        
        # 验证动作有效性
        if not self._validate_action(continuous_actions, discrete_actions):
            self.logger.warning("动作验证失败，使用默认动作")
            continuous_actions = np.zeros(5)
            discrete_actions = np.zeros(4, dtype=int)
        
        # 解析离散动作
        intervention_type = InterventionType(discrete_actions[0])
        focus_area = FocusArea(discrete_actions[1])
        intensity_level = IntensityLevel(discrete_actions[2])
        urgency_flag = bool(discrete_actions[3])
        
        # 解析连续动作
        continuous_params = {
            'study_time_adjustment': float(continuous_actions[0]),
            'exercise_time_adjustment': float(continuous_actions[1]),
            'sleep_schedule_adjustment': float(continuous_actions[2]),
            'social_time_adjustment': float(continuous_actions[3]),
            'intervention_intensity': float(continuous_actions[4])
        }
        
        # 生成具体干预参数
        intervention_params = self._generate_intervention_params(
            intervention_type, focus_area, intensity_level, 
            continuous_params, current_state
        )
        
        # 应用安全约束
        intervention_params = self._apply_safety_constraints(
            intervention_params, current_state
        )
        
        # 构建处理后的动作
        processed_action = {
            'intervention_type': intervention_type.name.lower(),
            'focus_area': focus_area.name.lower(),
            'intensity_level': intensity_level.name.lower(),
            'urgency_flag': urgency_flag,
            'continuous_params': continuous_params,
            'intervention_params': intervention_params,
            'execution_plan': self._create_execution_plan(intervention_params),
            'expected_effects': self._predict_effects(intervention_params, current_state)
        }
        
        self.logger.debug(f"动作处理完成: {intervention_type.name} - {focus_area.name}")
        
        return processed_action
    
    def _validate_action(self, continuous: np.ndarray, discrete: np.ndarray) -> bool:
        """验证动作有效性"""
        # 检查连续动作范围
        if len(continuous) != 5:
            return False
        
        if not np.all((-1.0 <= continuous) & (continuous <= 1.0)):
            return False
        
        # 检查离散动作范围
        if len(discrete) != 4:
            return False
        
        if not (0 <= discrete[0] <= 3):  # intervention_type
            return False
        if not (0 <= discrete[1] <= 2):  # focus_area
            return False
        if not (0 <= discrete[2] <= 2):  # intensity_level
            return False
        if not (0 <= discrete[3] <= 1):  # urgency_flag
            return False
        
        return True
    
    def _generate_intervention_params(self, 
                                    intervention_type: InterventionType,
                                    focus_area: FocusArea,
                                    intensity_level: IntensityLevel,
                                    continuous_params: Dict[str, float],
                                    current_state: Dict[str, float]) -> Dict[str, Any]:
        """生成具体的干预参数"""
        
        # 获取干预模板
        template_key = intervention_type.name.lower()
        template = self.intervention_templates.get(template_key, {})
        
        # 基础参数
        base_params = template.get('parameters', {})
        
        # 根据强度等级调整参数
        intensity_multiplier = {
            IntensityLevel.LOW: 0.5,
            IntensityLevel.MEDIUM: 1.0,
            IntensityLevel.HIGH: 1.5
        }[intensity_level]
        
        # 根据重点领域调整参数
        focus_multiplier = self._get_focus_multiplier(focus_area, current_state)
        
        # 生成具体参数
        intervention_params = {}
        
        for param_name, (min_val, max_val) in base_params.items():
            # 基础值（范围中点）
            base_value = (min_val + max_val) / 2
            
            # 应用强度调整
            adjusted_value = base_value * intensity_multiplier
            
            # 应用重点领域调整
            adjusted_value *= focus_multiplier
            
            # 应用连续参数的微调
            if 'time' in param_name:
                if 'study' in param_name:
                    adjusted_value *= (1 + continuous_params['study_time_adjustment'] * 0.3)
                elif 'exercise' in param_name:
                    adjusted_value *= (1 + continuous_params['exercise_time_adjustment'] * 0.3)
                elif 'sleep' in param_name:
                    adjusted_value *= (1 + continuous_params['sleep_schedule_adjustment'] * 0.3)
            
            # 应用总体强度调整
            adjusted_value *= (1 + continuous_params['intervention_intensity'] * 0.2)
            
            # 限制在合理范围内
            adjusted_value = np.clip(adjusted_value, min_val, max_val)
            
            intervention_params[param_name] = float(adjusted_value)
        
        # 添加时间调整参数
        intervention_params.update({
            'study_time_delta': continuous_params['study_time_adjustment'] * 2.0,  # ±2小时
            'exercise_time_delta': continuous_params['exercise_time_adjustment'] * 1.0,  # ±1小时
            'sleep_time_delta': continuous_params['sleep_schedule_adjustment'] * 1.0,  # ±1小时
            'social_time_delta': continuous_params['social_time_adjustment'] * 1.0,  # ±1小时
        })
        
        return intervention_params
    
    def _get_focus_multiplier(self, focus_area: FocusArea, current_state: Dict[str, float]) -> float:
        """根据重点领域和当前状态计算调整倍数"""
        
        if focus_area == FocusArea.ACADEMIC:
            # 学术重点：根据当前GPA调整
            current_gpa = current_state.get('current_gpa', 2.5)
            if current_gpa < 2.0:
                return 1.5  # 低GPA需要更强干预
            elif current_gpa > 3.5:
                return 0.8  # 高GPA需要较轻干预
            else:
                return 1.0
        
        elif focus_area == FocusArea.HEALTH:
            # 健康重点：根据健康状态调整
            health_status = current_state.get('health_status_encoded', 2)
            if health_status == 0:  # poor
                return 1.5
            elif health_status == 3:  # excellent
                return 0.8
            else:
                return 1.0
        
        elif focus_area == FocusArea.BALANCE:
            # 平衡重点：根据时间分配情况调整
            study_time = current_state.get('study_time', 6)
            exercise_time = current_state.get('exercise_hours', 2)
            social_time = current_state.get('social_time', 2)
            
            # 计算时间分配不平衡程度
            total_time = study_time + exercise_time + social_time
            if total_time > 0:
                study_ratio = study_time / total_time
                if study_ratio > 0.7 or study_ratio < 0.4:  # 学习时间过多或过少
                    return 1.3
            
            return 1.0
        
        return 1.0
    
    def _apply_safety_constraints(self, 
                                intervention_params: Dict[str, Any], 
                                current_state: Dict[str, float]) -> Dict[str, Any]:
        """应用安全约束"""
        
        constrained_params = intervention_params.copy()
        
        # 时间调整约束
        current_study_time = current_state.get('study_time', 6)
        current_sleep_time = current_state.get('sleep_hours', 7)
        current_exercise_time = current_state.get('exercise_hours', 2)
        
        # 学习时间约束
        study_delta = constrained_params.get('study_time_delta', 0)
        new_study_time = current_study_time + study_delta
        if new_study_time < 2.0:  # 最少2小时学习
            constrained_params['study_time_delta'] = 2.0 - current_study_time
        elif new_study_time > 12.0:  # 最多12小时学习
            constrained_params['study_time_delta'] = 12.0 - current_study_time
        
        # 睡眠时间约束
        sleep_delta = constrained_params.get('sleep_time_delta', 0)
        new_sleep_time = current_sleep_time + sleep_delta
        if new_sleep_time < 6.0:  # 最少6小时睡眠
            constrained_params['sleep_time_delta'] = 6.0 - current_sleep_time
        elif new_sleep_time > 10.0:  # 最多10小时睡眠
            constrained_params['sleep_time_delta'] = 10.0 - current_sleep_time
        
        # 运动时间约束
        exercise_delta = constrained_params.get('exercise_time_delta', 0)
        new_exercise_time = current_exercise_time + exercise_delta
        if new_exercise_time < 0.5:  # 最少0.5小时运动
            constrained_params['exercise_time_delta'] = 0.5 - current_exercise_time
        elif new_exercise_time > 4.0:  # 最多4小时运动
            constrained_params['exercise_time_delta'] = 4.0 - current_exercise_time
        
        # 总时间平衡约束
        total_delta = (constrained_params.get('study_time_delta', 0) + 
                      constrained_params.get('exercise_time_delta', 0) + 
                      constrained_params.get('social_time_delta', 0))
        
        if abs(total_delta) > 3.0:  # 总调整不超过3小时
            scale_factor = 3.0 / abs(total_delta)
            constrained_params['study_time_delta'] *= scale_factor
            constrained_params['exercise_time_delta'] *= scale_factor
            constrained_params['social_time_delta'] *= scale_factor
        
        return constrained_params
    
    def _create_execution_plan(self, intervention_params: Dict[str, Any]) -> Dict[str, Any]:
        """创建干预执行计划"""
        
        execution_plan = {
            'duration': 7,  # 执行周期（天）
            'phases': [],
            'monitoring_points': [],
            'success_criteria': {}
        }
        
        # 分阶段执行计划
        if abs(intervention_params.get('study_time_delta', 0)) > 1.0:
            execution_plan['phases'].append({
                'phase': 'adjustment',
                'duration': 3,
                'description': '逐步调整学习时间安排'
            })
        
        if abs(intervention_params.get('sleep_time_delta', 0)) > 0.5:
            execution_plan['phases'].append({
                'phase': 'sleep_optimization',
                'duration': 5,
                'description': '优化睡眠时间和质量'
            })
        
        # 监控点设置
        execution_plan['monitoring_points'] = [
            {'day': 2, 'metrics': ['sleep_quality', 'study_efficiency']},
            {'day': 5, 'metrics': ['academic_performance', 'health_status']},
            {'day': 7, 'metrics': ['overall_satisfaction', 'goal_achievement']}
        ]
        
        # 成功标准
        execution_plan['success_criteria'] = {
            'gpa_improvement': 0.1,
            'health_maintenance': True,
            'time_balance_score': 0.7
        }
        
        return execution_plan
    
    def _predict_effects(self, 
                        intervention_params: Dict[str, Any], 
                        current_state: Dict[str, float]) -> Dict[str, float]:
        """预测干预效果"""
        
        predicted_effects = {}
        
        # 学术表现预测
        study_time_delta = intervention_params.get('study_time_delta', 0)
        if study_time_delta > 0:
            predicted_effects['gpa_change'] = min(study_time_delta * 0.05, 0.3)  # 学习时间增加对GPA的正面影响
        else:
            predicted_effects['gpa_change'] = max(study_time_delta * 0.03, -0.2)  # 学习时间减少的负面影响
        
        # 健康状态预测
        sleep_time_delta = intervention_params.get('sleep_time_delta', 0)
        exercise_time_delta = intervention_params.get('exercise_time_delta', 0)
        
        health_change = 0
        if sleep_time_delta > 0:
            health_change += min(sleep_time_delta * 0.2, 0.5)
        if exercise_time_delta > 0:
            health_change += min(exercise_time_delta * 0.3, 0.5)
        
        predicted_effects['health_change'] = health_change
        
        # 生活平衡预测
        total_adjustment = abs(study_time_delta) + abs(sleep_time_delta) + abs(exercise_time_delta)
        if total_adjustment < 2.0:
            predicted_effects['balance_score'] = 0.8  # 小幅调整有利于平衡
        else:
            predicted_effects['balance_score'] = max(0.3, 0.8 - (total_adjustment - 2.0) * 0.1)
        
        # 整体满意度预测
        predicted_effects['satisfaction_score'] = (
            predicted_effects['gpa_change'] * 0.4 +
            predicted_effects['health_change'] * 0.3 +
            predicted_effects['balance_score'] * 0.3
        )
        
        return predicted_effects
    
    def get_action_summary(self, processed_action: Dict[str, Any]) -> str:
        """获取动作摘要描述"""
        
        intervention_type = processed_action['intervention_type']
        focus_area = processed_action['focus_area']
        intensity = processed_action['intensity_level']
        
        # 主要调整
        params = processed_action['intervention_params']
        adjustments = []
        
        if abs(params.get('study_time_delta', 0)) > 0.5:
            delta = params['study_time_delta']
            adjustments.append(f"学习时间{'增加' if delta > 0 else '减少'}{abs(delta):.1f}小时")
        
        if abs(params.get('sleep_time_delta', 0)) > 0.5:
            delta = params['sleep_time_delta']
            adjustments.append(f"睡眠时间{'增加' if delta > 0 else '减少'}{abs(delta):.1f}小时")
        
        if abs(params.get('exercise_time_delta', 0)) > 0.3:
            delta = params['exercise_time_delta']
            adjustments.append(f"运动时间{'增加' if delta > 0 else '减少'}{abs(delta):.1f}小时")
        
        adjustment_text = "，".join(adjustments) if adjustments else "维持当前安排"
        
        return f"{intensity}强度{intervention_type}干预，重点关注{focus_area}，{adjustment_text}"


if __name__ == "__main__":
    # 测试动作处理器
    import numpy as np
    
    # 创建测试配置
    config = {
        'intervention_types': ['study_support', 'health_guidance', 'schedule_optimization', 'resource_recommendation'],
        'intensity_range': [-1.0, 1.0]
    }
    
    # 创建动作处理器
    action_processor = ActionProcessor(config)
    
    # 创建测试动作
    test_action = {
        'continuous': np.array([0.5, -0.3, 0.2, 0.1, 0.8]),  # 5维连续动作
        'discrete': np.array([1, 0, 2, 1])  # 4维离散动作
    }
    
    # 创建测试状态
    test_state = {
        'current_gpa': 2.8,
        'health_status_encoded': 1,
        'study_time': 6.0,
        'sleep_hours': 7.0,
        'exercise_hours': 2.0,
        'social_time': 2.5
    }
    
    # 处理动作
    processed_action = action_processor.process_action(test_action, test_state)
    
    print("=== 动作处理结果 ===")
    print(f"干预类型: {processed_action['intervention_type']}")
    print(f"重点领域: {processed_action['focus_area']}")
    print(f"强度等级: {processed_action['intensity_level']}")
    print(f"紧急标志: {processed_action['urgency_flag']}")
    
    print("\n=== 干预参数 ===")
    for key, value in processed_action['intervention_params'].items():
        if isinstance(value, float):
            print(f"{key}: {value:.3f}")
        else:
            print(f"{key}: {value}")
    
    print("\n=== 预期效果 ===")
    for key, value in processed_action['expected_effects'].items():
        print(f"{key}: {value:.3f}")
    
    print(f"\n=== 动作摘要 ===")
    print(action_processor.get_action_summary(processed_action))