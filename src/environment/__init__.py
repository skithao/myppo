"""
强化学习环境模块

实现符合Gymnasium标准的学生行为优化强化学习环境，为PPO算法提供交互接口。

Author: sunsky
功能: 提供22维状态空间的学生行为优化环境
"""

from .student_env import StudentEnvironment, create_student_environment
from .state_manager import StateManager
from .action_processor import ActionProcessor
from .reward_calculator import RewardCalculator
from .dynamics_simulator import DynamicsSimulator
from .env_validator import EnvironmentValidator

__all__ = [
    'StudentEnvironment',
    'create_student_environment',
    'StateManager', 
    'ActionProcessor',
    'RewardCalculator',
    'DynamicsSimulator',
    'EnvironmentValidator'
]

__version__ = "1.0.0"