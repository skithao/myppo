# 源代码目录 (src/)

## 目录结构

```
src/
├── data_fusion/        # 数据融合模块
├── environment/        # 强化学习环境定义
├── models/             # 神经网络模型
├── training/           # 训练算法实现
├── evaluation/         # 模型评估与分析
└── utils/              # 通用工具函数
```

## 模块说明

### data_fusion/ - 数据融合模块
负责处理和整合6个学生数据集，实现多维度特征融合：
- 数据加载与预处理
- 特征工程与选择
- 数据标准化与归一化
- 时序数据对齐

### environment/ - 强化学习环境
实现符合Gymnasium标准的学生行为优化环境：
- 状态空间定义（22维特征）
- 动作空间设计（混合动作空间）
- 奖励函数实现（多目标优化）
- 环境动态模拟

### models/ - 神经网络模型
PPO算法相关的神经网络架构：
- Actor-Critic网络结构
- 特征提取网络
- 价值函数网络
- 策略网络

### training/ - 训练算法
PPO算法的训练实现：
- PPO核心算法
- 优化器配置
- 学习率调度
- 课程学习策略

### evaluation/ - 评估模块
模型性能评估与分析：
- 性能指标计算
- 结果可视化
- 对比分析
- 统计报告生成

### utils/ - 工具函数
通用的辅助功能：
- 配置文件解析
- 日志记录
- 数据工具
- 可视化工具

## 开发规范

### 代码风格
- 遵循PEP8规范
- 使用类型注解
- 详细的docstring文档
- 单元测试覆盖

### 导入规范
```python
# 标准库
import os
import sys
from typing import Dict, List, Tuple, Optional

# 第三方库
import torch
import numpy as np
import pandas as pd
from gymnasium import Env

# 本地模块
from src.utils.config import Config
from src.models.networks import ActorCritic
```

### 文件命名
- 模块文件：小写字母+下划线 (data_loader.py)
- 类名：驼峰命名 (StudentEnvironment)
- 函数名：小写字母+下划线 (load_data)
- 常量：大写字母+下划线 (MAX_EPISODE_LENGTH)

## 依赖关系

```mermaid
graph TD
    A[data_fusion] --> B[environment]
    B --> C[models]
    C --> D[training]
    D --> E[evaluation]
    F[utils] --> A
    F --> B
    F --> C
    F --> D
    F --> E
```

## 作者信息
- **Author**: sunsky
- **模块设计**: 基于PPO算法实践方案
- **代码规范**: 深度学习项目最佳实践