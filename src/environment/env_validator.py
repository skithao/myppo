"""
环境验证器

负责验证强化学习环境的正确性、一致性和安全性。
确保环境符合OpenAI Gym标准并满足教育场景的特定要求。

Author: sunsky
功能: 验证环境状态、动作和奖励的有效性
TODO: 添加性能基准测试和自动化验证流程
"""

import numpy as np
import gymnasium as gym
from typing import Dict, List, Optional, Any, Tuple, Union
import logging
from dataclasses import dataclass
from enum import Enum
import time
import warnings


class ValidationLevel(Enum):
    """验证级别枚举"""
    BASIC = "basic"           # 基础验证
    STANDARD = "standard"     # 标准验证
    COMPREHENSIVE = "comprehensive"  # 全面验证


class ValidationResult(Enum):
    """验证结果枚举"""
    PASS = "pass"
    WARNING = "warning"
    FAIL = "fail"


@dataclass
class ValidationReport:
    """验证报告"""
    test_name: str
    result: ValidationResult
    message: str
    details: Dict[str, Any] = None
    execution_time: float = 0.0


class EnvironmentValidator:
    """
    环境验证器
    
    负责：
    - 验证环境接口的正确性
    - 检查状态空间和动作空间的有效性
    - 验证奖励函数的合理性
    - 测试环境动态的一致性
    - 性能基准测试
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化环境验证器
        
        Args:
            config: 验证配置
        """
        self.config = config or {}
        self.validation_level = ValidationLevel(self.config.get('level', 'standard'))
        self.tolerance = self.config.get('tolerance', 1e-6)
        self.max_test_episodes = self.config.get('max_test_episodes', 10)
        
        # 验证报告
        self.reports: List[ValidationReport] = []
        
        # 性能基准
        self.performance_benchmarks = {
            'reset_time_ms': 50.0,      # 重置时间基准（毫秒）
            'step_time_ms': 20.0,       # 单步时间基准（毫秒）
            'memory_usage_mb': 100.0,   # 内存使用基准（MB）
            'reward_range': [-10.0, 10.0],  # 奖励范围基准
            'state_stability': 0.95     # 状态稳定性基准
        }
        
        # 日志
        self.logger = logging.getLogger(__name__)
    
    def validate_environment(self, env: gym.Env) -> Dict[str, Any]:
        """
        全面验证环境
        
        Args:
            env: 要验证的环境实例
            
        Returns:
            验证结果摘要
        """
        self.reports.clear()
        start_time = time.time()
        
        self.logger.info(f"开始环境验证 - 级别: {self.validation_level.value}")
        
        # 基础验证
        self._validate_gym_interface(env)
        self._validate_spaces(env)
        
        if self.validation_level in [ValidationLevel.STANDARD, ValidationLevel.COMPREHENSIVE]:
            # 标准验证
            self._validate_reset_functionality(env)
            self._validate_step_functionality(env)
            self._validate_reward_function(env)
            self._validate_state_transitions(env)
        
        if self.validation_level == ValidationLevel.COMPREHENSIVE:
            # 全面验证
            self._validate_episode_consistency(env)
            self._validate_action_effects(env)
            self._validate_boundary_conditions(env)
            self._performance_benchmark(env)
        
        total_time = time.time() - start_time
        
        # 生成验证摘要
        summary = self._generate_validation_summary(total_time)
        
        self.logger.info(f"环境验证完成 - 耗时: {total_time:.2f}s")
        
        return summary
    
    def _validate_gym_interface(self, env: gym.Env):
        """验证Gym接口合规性"""
        test_name = "Gym接口合规性"
        start_time = time.time()
        
        try:
            # 检查必需的属性
            required_attrs = ['observation_space', 'action_space', 'metadata']
            missing_attrs = [attr for attr in required_attrs if not hasattr(env, attr)]
            
            if missing_attrs:
                self._add_report(test_name, ValidationResult.FAIL, 
                               f"缺少必需属性: {missing_attrs}", 
                               execution_time=time.time() - start_time)
                return
            
            # 检查必需的方法
            required_methods = ['reset', 'step', 'render', 'close']
            missing_methods = [method for method in required_methods 
                             if not hasattr(env, method) or not callable(getattr(env, method))]
            
            if missing_methods:
                self._add_report(test_name, ValidationResult.FAIL,
                               f"缺少必需方法: {missing_methods}",
                               execution_time=time.time() - start_time)
                return
            
            # 检查metadata格式
            if not isinstance(env.metadata, dict):
                self._add_report(test_name, ValidationResult.WARNING,
                               "metadata应该是字典类型",
                               execution_time=time.time() - start_time)
            
            self._add_report(test_name, ValidationResult.PASS,
                           "Gym接口合规性检查通过",
                           execution_time=time.time() - start_time)
            
        except Exception as e:
            self._add_report(test_name, ValidationResult.FAIL,
                           f"接口验证异常: {str(e)}",
                           execution_time=time.time() - start_time)
    
    def _validate_spaces(self, env: gym.Env):
        """验证观测空间和动作空间"""
        test_name = "空间定义验证"
        start_time = time.time()
        
        try:
            # 验证观测空间
            obs_space = env.observation_space
            if not isinstance(obs_space, gym.Space):
                self._add_report(test_name, ValidationResult.FAIL,
                               "观测空间不是有效的gym.Space",
                               execution_time=time.time() - start_time)
                return
            
            # 验证动作空间
            action_space = env.action_space
            if not isinstance(action_space, gym.Space):
                self._add_report(test_name, ValidationResult.FAIL,
                               "动作空间不是有效的gym.Space",
                               execution_time=time.time() - start_time)
                return
            
            # 检查空间维度合理性
            details = {}
            
            if isinstance(obs_space, gym.spaces.Box):
                obs_shape = obs_space.shape
                details['observation_shape'] = obs_shape
                
                if len(obs_shape) == 0 or obs_shape[0] == 0:
                    self._add_report(test_name, ValidationResult.FAIL,
                                   "观测空间维度无效",
                                   details=details,
                                   execution_time=time.time() - start_time)
                    return
                
                # 检查观测空间边界
                if np.any(obs_space.low >= obs_space.high):
                    self._add_report(test_name, ValidationResult.WARNING,
                                   "观测空间边界可能有问题",
                                   details=details,
                                   execution_time=time.time() - start_time)
            
            if isinstance(action_space, gym.spaces.Dict):
                details['action_space_keys'] = list(action_space.spaces.keys())
                
                # 验证混合动作空间的结构
                if 'continuous' not in action_space.spaces or 'discrete' not in action_space.spaces:
                    self._add_report(test_name, ValidationResult.WARNING,
                                   "混合动作空间缺少continuous或discrete组件",
                                   details=details,
                                   execution_time=time.time() - start_time)
            
            # 测试空间采样
            try:
                obs_sample = obs_space.sample()
                action_sample = action_space.sample()
                
                details['obs_sample_shape'] = np.array(obs_sample).shape if hasattr(obs_sample, 'shape') else str(type(obs_sample))
                details['action_sample_type'] = str(type(action_sample))
                
                # 验证采样结果在空间内
                if not obs_space.contains(obs_sample):
                    self._add_report(test_name, ValidationResult.WARNING,
                                   "观测空间采样结果不在空间内",
                                   details=details,
                                   execution_time=time.time() - start_time)
                
                if not action_space.contains(action_sample):
                    self._add_report(test_name, ValidationResult.WARNING,
                                   "动作空间采样结果不在空间内",
                                   details=details,
                                   execution_time=time.time() - start_time)
                
            except Exception as e:
                self._add_report(test_name, ValidationResult.WARNING,
                               f"空间采样测试失败: {str(e)}",
                               details=details,
                               execution_time=time.time() - start_time)
                return
            
            self._add_report(test_name, ValidationResult.PASS,
                           "空间定义验证通过",
                           details=details,
                           execution_time=time.time() - start_time)
            
        except Exception as e:
            self._add_report(test_name, ValidationResult.FAIL,
                           f"空间验证异常: {str(e)}",
                           execution_time=time.time() - start_time)
    
    def _validate_reset_functionality(self, env: gym.Env):
        """验证重置功能"""
        test_name = "重置功能验证"
        start_time = time.time()
        
        try:
            details = {}
            
            # 测试基本重置
            obs, info = env.reset()
            
            # 验证返回值类型
            if not isinstance(info, dict):
                self._add_report(test_name, ValidationResult.FAIL,
                               "reset()应该返回(observation, info)，其中info是字典",
                               execution_time=time.time() - start_time)
                return
            
            # 验证观测格式
            if not env.observation_space.contains(obs):
                self._add_report(test_name, ValidationResult.FAIL,
                               "reset()返回的观测不在观测空间内",
                               execution_time=time.time() - start_time)
                return
            
            details['obs_shape'] = obs.shape if hasattr(obs, 'shape') else str(type(obs))
            details['info_keys'] = list(info.keys())
            
            # 测试带种子的重置
            obs1, info1 = env.reset(seed=42)
            obs2, info2 = env.reset(seed=42)
            
            # 验证种子一致性
            if not np.allclose(obs1, obs2, atol=self.tolerance):
                self._add_report(test_name, ValidationResult.WARNING,
                               "相同种子的重置结果不一致",
                               details=details,
                               execution_time=time.time() - start_time)
            
            # 测试多次重置
            reset_times = []
            for _ in range(5):
                reset_start = time.time()
                env.reset()
                reset_times.append((time.time() - reset_start) * 1000)  # 转换为毫秒
            
            avg_reset_time = np.mean(reset_times)
            details['avg_reset_time_ms'] = avg_reset_time
            
            if avg_reset_time > self.performance_benchmarks['reset_time_ms']:
                self._add_report(test_name, ValidationResult.WARNING,
                               f"重置时间过长: {avg_reset_time:.2f}ms",
                               details=details,
                               execution_time=time.time() - start_time)
            else:
                self._add_report(test_name, ValidationResult.PASS,
                               "重置功能验证通过",
                               details=details,
                               execution_time=time.time() - start_time)
            
        except Exception as e:
            self._add_report(test_name, ValidationResult.FAIL,
                           f"重置功能验证异常: {str(e)}",
                           execution_time=time.time() - start_time)
    
    def _validate_step_functionality(self, env: gym.Env):
        """验证步进功能"""
        test_name = "步进功能验证"
        start_time = time.time()
        
        try:
            details = {}
            
            # 重置环境
            obs, info = env.reset(seed=42)
            
            # 测试步进
            action = env.action_space.sample()
            step_result = env.step(action)
            
            # 验证返回值格式
            if len(step_result) != 5:
                self._add_report(test_name, ValidationResult.FAIL,
                               "step()应该返回5个值: (obs, reward, terminated, truncated, info)",
                               execution_time=time.time() - start_time)
                return
            
            next_obs, reward, terminated, truncated, step_info = step_result
            
            # 验证返回值类型
            if not env.observation_space.contains(next_obs):
                self._add_report(test_name, ValidationResult.FAIL,
                               "step()返回的观测不在观测空间内",
                               execution_time=time.time() - start_time)
                return
            
            if not isinstance(reward, (int, float, np.number)):
                self._add_report(test_name, ValidationResult.FAIL,
                               "奖励应该是数值类型",
                               execution_time=time.time() - start_time)
                return
            
            if not isinstance(terminated, bool):
                self._add_report(test_name, ValidationResult.FAIL,
                               "terminated应该是布尔类型",
                               execution_time=time.time() - start_time)
                return
            
            if not isinstance(truncated, bool):
                self._add_report(test_name, ValidationResult.FAIL,
                               "truncated应该是布尔类型",
                               execution_time=time.time() - start_time)
                return
            
            if not isinstance(step_info, dict):
                self._add_report(test_name, ValidationResult.FAIL,
                               "info应该是字典类型",
                               execution_time=time.time() - start_time)
                return
            
            details['reward_value'] = float(reward)
            details['terminated'] = terminated
            details['truncated'] = truncated
            details['info_keys'] = list(step_info.keys())
            
            # 测试步进性能
            step_times = []
            for _ in range(10):
                action = env.action_space.sample()
                step_start = time.time()
                env.step(action)
                step_times.append((time.time() - step_start) * 1000)
                
                if terminated or truncated:
                    env.reset()
            
            avg_step_time = np.mean(step_times)
            details['avg_step_time_ms'] = avg_step_time
            
            if avg_step_time > self.performance_benchmarks['step_time_ms']:
                self._add_report(test_name, ValidationResult.WARNING,
                               f"步进时间过长: {avg_step_time:.2f}ms",
                               details=details,
                               execution_time=time.time() - start_time)
            else:
                self._add_report(test_name, ValidationResult.PASS,
                               "步进功能验证通过",
                               details=details,
                               execution_time=time.time() - start_time)
            
        except Exception as e:
            self._add_report(test_name, ValidationResult.FAIL,
                           f"步进功能验证异常: {str(e)}",
                           execution_time=time.time() - start_time)
    
    def _validate_reward_function(self, env: gym.Env):
        """验证奖励函数"""
        test_name = "奖励函数验证"
        start_time = time.time()
        
        try:
            details = {}
            rewards = []
            
            # 收集多个episode的奖励
            for episode in range(min(5, self.max_test_episodes)):
                env.reset(seed=episode)
                episode_rewards = []
                
                for step in range(50):  # 最多50步
                    action = env.action_space.sample()
                    _, reward, terminated, truncated, _ = env.step(action)
                    
                    episode_rewards.append(reward)
                    rewards.append(reward)
                    
                    if terminated or truncated:
                        break
            
            if not rewards:
                self._add_report(test_name, ValidationResult.FAIL,
                               "未能收集到奖励数据",
                               execution_time=time.time() - start_time)
                return
            
            # 奖励统计
            reward_array = np.array(rewards)
            details['reward_count'] = len(rewards)
            details['reward_mean'] = float(np.mean(reward_array))
            details['reward_std'] = float(np.std(reward_array))
            details['reward_min'] = float(np.min(reward_array))
            details['reward_max'] = float(np.max(reward_array))
            
            # 检查奖励范围
            expected_min, expected_max = self.performance_benchmarks['reward_range']
            
            if details['reward_min'] < expected_min * 1.5 or details['reward_max'] > expected_max * 1.5:
                self._add_report(test_name, ValidationResult.WARNING,
                               f"奖励范围超出预期: [{details['reward_min']:.3f}, {details['reward_max']:.3f}]",
                               details=details,
                               execution_time=time.time() - start_time)
            
            # 检查奖励分布
            if np.all(reward_array == reward_array[0]):
                self._add_report(test_name, ValidationResult.WARNING,
                               "所有奖励值相同，可能缺乏变化",
                               details=details,
                               execution_time=time.time() - start_time)
            
            # 检查异常值
            if np.any(np.isnan(reward_array)) or np.any(np.isinf(reward_array)):
                self._add_report(test_name, ValidationResult.FAIL,
                               "奖励包含NaN或无穷值",
                               details=details,
                               execution_time=time.time() - start_time)
                return
            
            self._add_report(test_name, ValidationResult.PASS,
                           "奖励函数验证通过",
                           details=details,
                           execution_time=time.time() - start_time)
            
        except Exception as e:
            self._add_report(test_name, ValidationResult.FAIL,
                           f"奖励函数验证异常: {str(e)}",
                           execution_time=time.time() - start_time)
    
    def _validate_state_transitions(self, env: gym.Env):
        """验证状态转换"""
        test_name = "状态转换验证"
        start_time = time.time()
        
        try:
            details = {}
            
            # 测试状态转换的一致性
            env.reset(seed=42)
            
            # 记录状态序列
            states = []
            actions = []
            
            for step in range(20):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                
                states.append(obs.copy() if hasattr(obs, 'copy') else obs)
                actions.append(action)
                
                if terminated or truncated:
                    break
            
            if len(states) < 2:
                self._add_report(test_name, ValidationResult.WARNING,
                               "状态序列太短，无法验证转换",
                               execution_time=time.time() - start_time)
                return
            
            # 检查状态变化
            state_changes = []
            for i in range(1, len(states)):
                if hasattr(states[i], 'shape'):
                    change = np.linalg.norm(states[i] - states[i-1])
                    state_changes.append(change)
            
            if state_changes:
                details['avg_state_change'] = float(np.mean(state_changes))
                details['max_state_change'] = float(np.max(state_changes))
                details['min_state_change'] = float(np.min(state_changes))
                
                # 检查状态是否有变化
                if np.all(np.array(state_changes) < self.tolerance):
                    self._add_report(test_name, ValidationResult.WARNING,
                                   "状态几乎没有变化，可能存在问题",
                                   details=details,
                                   execution_time=time.time() - start_time)
                
                # 检查状态变化是否过大
                if np.any(np.array(state_changes) > 10.0):
                    self._add_report(test_name, ValidationResult.WARNING,
                                   "状态变化过大，可能不稳定",
                                   details=details,
                                   execution_time=time.time() - start_time)
            
            # 测试相同动作的一致性
            env.reset(seed=42)
            fixed_action = env.action_space.sample()
            
            results1 = []
            for _ in range(3):
                obs, reward, terminated, truncated, info = env.step(fixed_action)
                results1.append((obs.copy() if hasattr(obs, 'copy') else obs, reward))
                if terminated or truncated:
                    break
            
            env.reset(seed=42)
            results2 = []
            for _ in range(len(results1)):
                obs, reward, terminated, truncated, info = env.step(fixed_action)
                results2.append((obs.copy() if hasattr(obs, 'copy') else obs, reward))
                if terminated or truncated:
                    break
            
            # 检查一致性
            consistency_ok = True
            for i in range(min(len(results1), len(results2))):
                obs1, reward1 = results1[i]
                obs2, reward2 = results2[i]
                
                if hasattr(obs1, 'shape'):
                    if not np.allclose(obs1, obs2, atol=self.tolerance):
                        consistency_ok = False
                        break
                
                if abs(reward1 - reward2) > self.tolerance:
                    consistency_ok = False
                    break
            
            if not consistency_ok:
                self._add_report(test_name, ValidationResult.WARNING,
                               "相同种子和动作的结果不一致",
                               details=details,
                               execution_time=time.time() - start_time)
            else:
                self._add_report(test_name, ValidationResult.PASS,
                               "状态转换验证通过",
                               details=details,
                               execution_time=time.time() - start_time)
            
        except Exception as e:
            self._add_report(test_name, ValidationResult.FAIL,
                           f"状态转换验证异常: {str(e)}",
                           execution_time=time.time() - start_time)
    
    def _validate_episode_consistency(self, env: gym.Env):
        """验证episode一致性"""
        test_name = "Episode一致性验证"
        start_time = time.time()
        
        try:
            details = {}
            episode_lengths = []
            episode_rewards = []
            
            # 运行多个episode
            for episode in range(min(5, self.max_test_episodes)):
                env.reset(seed=episode)
                
                episode_length = 0
                episode_reward = 0
                
                for step in range(200):  # 最大步数限制
                    action = env.action_space.sample()
                    obs, reward, terminated, truncated, info = env.step(action)
                    
                    episode_length += 1
                    episode_reward += reward
                    
                    if terminated or truncated:
                        break
                
                episode_lengths.append(episode_length)
                episode_rewards.append(episode_reward)
            
            details['episode_count'] = len(episode_lengths)
            details['avg_episode_length'] = float(np.mean(episode_lengths))
            details['std_episode_length'] = float(np.std(episode_lengths))
            details['avg_episode_reward'] = float(np.mean(episode_rewards))
            details['std_episode_reward'] = float(np.std(episode_rewards))
            
            # 检查episode长度的合理性
            if details['avg_episode_length'] < 5:
                self._add_report(test_name, ValidationResult.WARNING,
                               "Episode平均长度过短",
                               details=details,
                               execution_time=time.time() - start_time)
            elif details['avg_episode_length'] > 180:
                self._add_report(test_name, ValidationResult.WARNING,
                               "Episode平均长度过长",
                               details=details,
                               execution_time=time.time() - start_time)
            else:
                self._add_report(test_name, ValidationResult.PASS,
                               "Episode一致性验证通过",
                               details=details,
                               execution_time=time.time() - start_time)
            
        except Exception as e:
            self._add_report(test_name, ValidationResult.FAIL,
                           f"Episode一致性验证异常: {str(e)}",
                           execution_time=time.time() - start_time)
    
    def _validate_action_effects(self, env: gym.Env):
        """验证动作效果"""
        test_name = "动作效果验证"
        start_time = time.time()
        
        try:
            details = {}
            
            # 测试不同动作的效果差异
            env.reset(seed=42)
            
            # 记录初始状态
            initial_obs, _ = env.reset(seed=42)
            
            # 测试多种动作
            action_effects = []
            
            for _ in range(10):
                env.reset(seed=42)  # 重置到相同初始状态
                
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                
                # 计算状态变化
                if hasattr(obs, 'shape') and hasattr(initial_obs, 'shape'):
                    state_change = np.linalg.norm(obs - initial_obs)
                    action_effects.append({
                        'action': action,
                        'reward': reward,
                        'state_change': state_change
                    })
            
            if action_effects:
                rewards = [effect['reward'] for effect in action_effects]
                state_changes = [effect['state_change'] for effect in action_effects]
                
                details['reward_variance'] = float(np.var(rewards))
                details['state_change_variance'] = float(np.var(state_changes))
                
                # 检查动作是否有不同效果
                if details['reward_variance'] < self.tolerance:
                    self._add_report(test_name, ValidationResult.WARNING,
                                   "不同动作的奖励效果相同",
                                   details=details,
                                   execution_time=time.time() - start_time)
                elif details['state_change_variance'] < self.tolerance:
                    self._add_report(test_name, ValidationResult.WARNING,
                                   "不同动作的状态变化相同",
                                   details=details,
                                   execution_time=time.time() - start_time)
                else:
                    self._add_report(test_name, ValidationResult.PASS,
                                   "动作效果验证通过",
                                   details=details,
                                   execution_time=time.time() - start_time)
            else:
                self._add_report(test_name, ValidationResult.FAIL,
                               "无法收集动作效果数据",
                               execution_time=time.time() - start_time)
            
        except Exception as e:
            self._add_report(test_name, ValidationResult.FAIL,
                           f"动作效果验证异常: {str(e)}",
                           execution_time=time.time() - start_time)
    
    def _validate_boundary_conditions(self, env: gym.Env):
        """验证边界条件"""
        test_name = "边界条件验证"
        start_time = time.time()
        
        try:
            details = {}
            
            # 测试极端动作
            env.reset(seed=42)
            
            # 如果是Box空间，测试边界值
            if isinstance(env.action_space, gym.spaces.Dict):
                action_space = env.action_space
                
                # 测试连续动作的边界
                if 'continuous' in action_space.spaces:
                    continuous_space = action_space.spaces['continuous']
                    if isinstance(continuous_space, gym.spaces.Box):
                        # 测试最小值
                        min_action = {
                            'continuous': continuous_space.low,
                            'discrete': action_space.spaces['discrete'].sample()
                        }
                        
                        try:
                            obs, reward, terminated, truncated, info = env.step(min_action)
                            details['min_action_test'] = 'pass'
                        except Exception as e:
                            details['min_action_test'] = f'fail: {str(e)}'
                        
                        # 测试最大值
                        max_action = {
                            'continuous': continuous_space.high,
                            'discrete': action_space.spaces['discrete'].sample()
                        }
                        
                        try:
                            env.reset(seed=42)
                            obs, reward, terminated, truncated, info = env.step(max_action)
                            details['max_action_test'] = 'pass'
                        except Exception as e:
                            details['max_action_test'] = f'fail: {str(e)}'
            
            # 测试长episode
            env.reset(seed=42)
            long_episode_steps = 0
            
            try:
                for step in range(500):  # 测试长episode
                    action = env.action_space.sample()
                    obs, reward, terminated, truncated, info = env.step(action)
                    long_episode_steps += 1
                    
                    if terminated or truncated:
                        break
                
                details['max_episode_length'] = long_episode_steps
                
            except Exception as e:
                details['long_episode_error'] = str(e)
            
            self._add_report(test_name, ValidationResult.PASS,
                           "边界条件验证完成",
                           details=details,
                           execution_time=time.time() - start_time)
            
        except Exception as e:
            self._add_report(test_name, ValidationResult.FAIL,
                           f"边界条件验证异常: {str(e)}",
                           execution_time=time.time() - start_time)
    
    def _performance_benchmark(self, env: gym.Env):
        """性能基准测试"""
        test_name = "性能基准测试"
        start_time = time.time()
        
        try:
            details = {}
            
            # 重置性能测试
            reset_times = []
            for _ in range(20):
                reset_start = time.time()
                env.reset()
                reset_times.append((time.time() - reset_start) * 1000)
            
            details['avg_reset_time_ms'] = float(np.mean(reset_times))
            details['max_reset_time_ms'] = float(np.max(reset_times))
            
            # 步进性能测试
            step_times = []
            env.reset(seed=42)
            
            for _ in range(100):
                action = env.action_space.sample()
                step_start = time.time()
                obs, reward, terminated, truncated, info = env.step(action)
                step_times.append((time.time() - step_start) * 1000)
                
                if terminated or truncated:
                    env.reset()
            
            details['avg_step_time_ms'] = float(np.mean(step_times))
            details['max_step_time_ms'] = float(np.max(step_times))
            
            # 内存使用估算（简化）
            import sys
            details['estimated_memory_mb'] = sys.getsizeof(env) / (1024 * 1024)
            
            # 性能评估
            performance_issues = []
            
            if details['avg_reset_time_ms'] > self.performance_benchmarks['reset_time_ms']:
                performance_issues.append(f"重置时间过长: {details['avg_reset_time_ms']:.2f}ms")
            
            if details['avg_step_time_ms'] > self.performance_benchmarks['step_time_ms']:
                performance_issues.append(f"步进时间过长: {details['avg_step_time_ms']:.2f}ms")
            
            if performance_issues:
                self._add_report(test_name, ValidationResult.WARNING,
                               f"性能问题: {'; '.join(performance_issues)}",
                               details=details,
                               execution_time=time.time() - start_time)
            else:
                self._add_report(test_name, ValidationResult.PASS,
                               "性能基准测试通过",
                               details=details,
                               execution_time=time.time() - start_time)
            
        except Exception as e:
            self._add_report(test_name, ValidationResult.FAIL,
                           f"性能基准测试异常: {str(e)}",
                           execution_time=time.time() - start_time)
    
    def _add_report(self, test_name: str, result: ValidationResult, message: str, 
                   details: Dict[str, Any] = None, execution_time: float = 0.0):
        """添加验证报告"""
        report = ValidationReport(
            test_name=test_name,
            result=result,
            message=message,
            details=details or {},
            execution_time=execution_time
        )
        self.reports.append(report)
        
        # 根据结果级别记录日志
        if result == ValidationResult.FAIL:
            self.logger.error(f"{test_name}: {message}")
        elif result == ValidationResult.WARNING:
            self.logger.warning(f"{test_name}: {message}")
        else:
            self.logger.info(f"{test_name}: {message}")
    
    def _generate_validation_summary(self, total_time: float) -> Dict[str, Any]:
        """生成验证摘要"""
        
        # 统计结果
        result_counts = {
            ValidationResult.PASS: 0,
            ValidationResult.WARNING: 0,
            ValidationResult.FAIL: 0
        }
        
        for report in self.reports:
            result_counts[report.result] += 1
        
        # 计算总体评分
        total_tests = len(self.reports)
        if total_tests > 0:
            score = (result_counts[ValidationResult.PASS] * 100 + 
                    result_counts[ValidationResult.WARNING] * 50) / total_tests
        else:
            score = 0
        
        # 确定总体状态
        if result_counts[ValidationResult.FAIL] > 0:
            overall_status = "FAIL"
        elif result_counts[ValidationResult.WARNING] > 0:
            overall_status = "WARNING"
        else:
            overall_status = "PASS"
        
        summary = {
            'overall_status': overall_status,
            'score': score,
            'total_tests': total_tests,
            'results': {
                'pass': result_counts[ValidationResult.PASS],
                'warning': result_counts[ValidationResult.WARNING],
                'fail': result_counts[ValidationResult.FAIL]
            },
            'execution_time': total_time,
            'validation_level': self.validation_level.value,
            'reports': [
                {
                    'test_name': report.test_name,
                    'result': report.result.value,
                    'message': report.message,
                    'details': report.details,
                    'execution_time': report.execution_time
                }
                for report in self.reports
            ]
        }
        
        return summary
    
    def print_validation_report(self, summary: Dict[str, Any]):
        """打印验证报告"""
        print("\n" + "="*60)
        print("环境验证报告")
        print("="*60)
        
        print(f"总体状态: {summary['overall_status']}")
        print(f"评分: {summary['score']:.1f}/100")
        print(f"验证级别: {summary['validation_level']}")
        print(f"执行时间: {summary['execution_time']:.2f}s")
        print(f"测试总数: {summary['total_tests']}")
        
        results = summary['results']
        print(f"  通过: {results['pass']}")
        print(f"  警告: {results['warning']}")
        print(f"  失败: {results['fail']}")
        
        print("\n详细报告:")
        print("-"*60)
        
        for report in summary['reports']:
            status_symbol = {
                'pass': '✓',
                'warning': '⚠',
                'fail': '✗'
            }.get(report['result'], '?')
            
            print(f"{status_symbol} {report['test_name']}: {report['message']}")
            
            if report['details']:
                for key, value in report['details'].items():
                    if isinstance(value, float):
                        print(f"    {key}: {value:.3f}")
                    else:
                        print(f"    {key}: {value}")
        
        print("="*60)


if __name__ == "__main__":
    # 测试验证器（需要实际的环境实例）
    print("环境验证器测试")
    print("注意：需要实际的环境实例才能运行完整测试")
    
    # 创建验证器
    validator = EnvironmentValidator({
        'level': 'comprehensive',
        'max_test_episodes': 3
    })
    
    print(f"验证器已创建 - 级别: {validator.validation_level.value}")
    print(f"性能基准: {validator.performance_benchmarks}")