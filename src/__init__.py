"""
PPO算法学生行为优化项目
Author: sunsky

这是一个基于PPO（Proximal Policy Optimization）算法的强化学习项目，
专注于学生行为优化和学习效果提升。

主要模块:
- data_fusion: 数据融合和预处理
- environment: 强化学习环境
- models: 神经网络模型
- training: 训练算法
- evaluation: 评估工具
- utils: 通用工具
"""

__version__ = "0.1.0"
__author__ = "sunsky"
__email__ = "sunsky@example.com"

# 导入核心组件
from . import data_fusion
from . import environment
from . import models
from . import training
from . import evaluation
from . import utils

# 版本信息
VERSION_INFO = {
    "version": __version__,
    "author": __author__,
    "description": "PPO算法学生行为优化项目",
    "python_requires": ">=3.8",
    "pytorch_version": ">=2.0.0",
}

def get_version():
    """获取版本信息"""
    return __version__

def get_info():
    """获取项目信息"""
    return VERSION_INFO

# 设置日志
import logging
logging.getLogger(__name__).addHandler(logging.NullHandler())