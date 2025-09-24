# 🛠️ 脚本工具目录

本目录包含PPO算法实践项目的各种自动化脚本和工具，用于简化开发、训练、部署和维护流程。

## 📁 目录结构

```
scripts/
├── README.md                    # 本文件，脚本说明
├── setup/                       # 环境配置脚本
│   ├── install_dependencies.py  # 依赖安装脚本
│   ├── setup_environment.py     # 环境初始化脚本
│   ├── check_system.py          # 系统检查脚本
│   └── create_directories.py    # 目录结构创建
├── data/                        # 数据处理脚本
│   ├── download_datasets.py     # 数据集下载脚本
│   ├── preprocess_data.py       # 数据预处理脚本
│   ├── validate_data.py         # 数据验证脚本
│   ├── split_datasets.py        # 数据集划分脚本
│   └── generate_synthetic.py    # 合成数据生成
├── training/                    # 训练相关脚本
│   ├── train_model.py           # 模型训练脚本
│   ├── resume_training.py       # 恢复训练脚本
│   ├── distributed_train.py     # 分布式训练脚本
│   ├── hyperparameter_search.py # 超参数搜索脚本
│   └── curriculum_training.py   # 课程学习训练
├── evaluation/                  # 评估分析脚本
│   ├── evaluate_model.py        # 模型评估脚本
│   ├── benchmark_performance.py # 性能基准测试
│   ├── compare_models.py        # 模型对比分析
│   ├── generate_reports.py      # 报告生成脚本
│   └── visualize_results.py     # 结果可视化
├── deployment/                  # 部署相关脚本
│   ├── export_model.py          # 模型导出脚本
│   ├── build_docker.py          # Docker镜像构建
│   ├── deploy_cloud.py          # 云端部署脚本
│   ├── setup_monitoring.py      # 监控配置脚本
│   └── health_check.py          # 健康检查脚本
├── maintenance/                 # 维护工具脚本
│   ├── cleanup_logs.py          # 日志清理脚本
│   ├── backup_models.py         # 模型备份脚本
│   ├── update_configs.py        # 配置更新脚本
│   ├── check_dependencies.py    # 依赖检查脚本
│   └── system_monitor.py        # 系统监控脚本
├── utils/                       # 通用工具脚本
│   ├── file_operations.py       # 文件操作工具
│   ├── config_manager.py        # 配置管理工具
│   ├── logger_setup.py          # 日志配置工具
│   ├── gpu_utils.py             # GPU工具函数
│   └── notification.py          # 通知工具
└── batch/                       # 批处理脚本
    ├── run_experiments.py       # 批量实验运行
    ├── process_results.py       # 批量结果处理
    ├── generate_configs.py      # 批量配置生成
    └── submit_jobs.py           # 作业提交脚本
```

## 🚀 核心脚本功能

### 1. 环境配置脚本 (`setup/`)

#### `install_dependencies.py`
```python
"""
依赖安装脚本
Author: sunsky

功能：
- 自动检测系统环境（Windows/Linux/macOS）
- 安装Python依赖包
- 配置CUDA环境（如果需要）
- 验证安装结果

使用方法：
python scripts/setup/install_dependencies.py --gpu --dev
"""

import subprocess
import sys
import platform
import argparse
from pathlib import Path

def install_pytorch_gpu():
    """安装GPU版本PyTorch"""
    if platform.system() == "Windows":
        cmd = "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118"
    else:
        cmd = "pip install torch torchvision torchaudio"
    
    subprocess.run(cmd.split(), check=True)

def install_basic_requirements():
    """安装基础依赖"""
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)

def install_dev_requirements():
    """安装开发依赖"""
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements-dev.txt"], check=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="安装项目依赖")
    parser.add_argument("--gpu", action="store_true", help="安装GPU版本")
    parser.add_argument("--dev", action="store_true", help="安装开发依赖")
    
    args = parser.parse_args()
    
    print("🔧 开始安装依赖...")
    
    # 安装基础依赖
    install_basic_requirements()
    
    # 安装GPU版本
    if args.gpu:
        install_pytorch_gpu()
    
    # 安装开发依赖
    if args.dev:
        install_dev_requirements()
    
    print("✅ 依赖安装完成！")
```

#### `setup_environment.py`
```python
"""
环境初始化脚本
Author: sunsky

功能：
- 创建必要的目录结构
- 初始化配置文件
- 设置环境变量
- 生成示例数据

使用方法：
python scripts/setup/setup_environment.py --create-sample-data
"""

import os
import shutil
from pathlib import Path
import yaml

def create_directory_structure():
    """创建目录结构"""
    directories = [
        "data/raw", "data/processed", "data/synthetic",
        "logs/training", "logs/evaluation", "logs/tensorboard",
        "checkpoints/models", "checkpoints/experiments",
        "results/plots", "results/reports", "results/metrics"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"📁 创建目录: {directory}")

def initialize_configs():
    """初始化配置文件"""
    default_config = {
        'model': {
            'state_dim': 128,
            'action_dim': 64,
            'hidden_dim': 256,
            'learning_rate': 3e-4
        },
        'training': {
            'batch_size': 64,
            'epochs': 100,
            'save_interval': 10
        },
        'environment': {
            'max_episode_length': 1000,
            'reward_scale': 1.0
        }
    }
    
    config_path = Path("configs/default.yaml")
    config_path.parent.mkdir(exist_ok=True)
    
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(default_config, f, default_flow_style=False, allow_unicode=True)
    
    print(f"⚙️ 创建配置文件: {config_path}")

if __name__ == "__main__":
    print("🚀 初始化项目环境...")
    
    create_directory_structure()
    initialize_configs()
    
    print("✅ 环境初始化完成！")
```

### 2. 数据处理脚本 (`data/`)

#### `preprocess_data.py`
```python
"""
数据预处理脚本
Author: sunsky

功能：
- 加载原始学生数据
- 数据清洗和标准化
- 特征工程
- 保存处理后的数据

使用方法：
python scripts/data/preprocess_data.py --input data/raw --output data/processed
"""

import pandas as pd
import numpy as np
from pathlib import Path
import argparse
from sklearn.preprocessing import StandardScaler
import joblib

def load_student_data(data_path):
    """加载学生数据"""
    data_files = {
        'academic': 'academic_performance.csv',
        'behavior': 'student_behavior.csv',
        'engagement': 'learning_engagement.csv',
        'social': 'social_interaction.csv',
        'emotional': 'emotional_state.csv',
        'physical': 'physical_activity.csv'
    }
    
    datasets = {}
    for name, filename in data_files.items():
        file_path = Path(data_path) / filename
        if file_path.exists():
            datasets[name] = pd.read_csv(file_path)
            print(f"📊 加载数据集: {name} ({len(datasets[name])} 条记录)")
        else:
            print(f"⚠️ 数据文件不存在: {file_path}")
    
    return datasets

def clean_data(datasets):
    """数据清洗"""
    cleaned_datasets = {}
    
    for name, df in datasets.items():
        # 删除重复行
        df_clean = df.drop_duplicates()
        
        # 处理缺失值
        numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
        df_clean[numeric_columns] = df_clean[numeric_columns].fillna(df_clean[numeric_columns].mean())
        
        # 处理异常值（使用IQR方法）
        for col in numeric_columns:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
        
        cleaned_datasets[name] = df_clean
        print(f"🧹 清洗完成: {name} ({len(df_clean)} 条记录)")
    
    return cleaned_datasets

def feature_engineering(datasets):
    """特征工程"""
    engineered_datasets = {}
    
    for name, df in datasets.items():
        df_features = df.copy()
        
        # 添加时间特征
        if 'timestamp' in df.columns:
            df_features['hour'] = pd.to_datetime(df['timestamp']).dt.hour
            df_features['day_of_week'] = pd.to_datetime(df['timestamp']).dt.dayofweek
            df_features['is_weekend'] = df_features['day_of_week'].isin([5, 6]).astype(int)
        
        # 添加统计特征
        numeric_columns = df_features.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) > 1:
            df_features['feature_mean'] = df_features[numeric_columns].mean(axis=1)
            df_features['feature_std'] = df_features[numeric_columns].std(axis=1)
        
        engineered_datasets[name] = df_features
        print(f"🔧 特征工程完成: {name} ({df_features.shape[1]} 个特征)")
    
    return engineered_datasets

def normalize_data(datasets, output_path):
    """数据标准化"""
    normalized_datasets = {}
    scalers = {}
    
    for name, df in datasets.items():
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_columns) > 0:
            scaler = StandardScaler()
            df_normalized = df.copy()
            df_normalized[numeric_columns] = scaler.fit_transform(df[numeric_columns])
            
            # 保存标准化器
            scaler_path = Path(output_path) / f"{name}_scaler.pkl"
            joblib.dump(scaler, scaler_path)
            
            scalers[name] = scaler
            normalized_datasets[name] = df_normalized
            
            print(f"📏 标准化完成: {name}")
        else:
            normalized_datasets[name] = df
    
    return normalized_datasets, scalers

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="数据预处理")
    parser.add_argument("--input", required=True, help="输入数据目录")
    parser.add_argument("--output", required=True, help="输出数据目录")
    
    args = parser.parse_args()
    
    print("🔄 开始数据预处理...")
    
    # 创建输出目录
    Path(args.output).mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    datasets = load_student_data(args.input)
    
    # 数据清洗
    cleaned_datasets = clean_data(datasets)
    
    # 特征工程
    engineered_datasets = feature_engineering(cleaned_datasets)
    
    # 数据标准化
    normalized_datasets, scalers = normalize_data(engineered_datasets, args.output)
    
    # 保存处理后的数据
    for name, df in normalized_datasets.items():
        output_file = Path(args.output) / f"{name}_processed.csv"
        df.to_csv(output_file, index=False)
        print(f"💾 保存数据: {output_file}")
    
    print("✅ 数据预处理完成！")
```

### 3. 训练脚本 (`training/`)

#### `train_model.py`
```python
"""
模型训练脚本
Author: sunsky

功能：
- 加载配置和数据
- 初始化模型和环境
- 执行PPO训练
- 保存模型和日志

使用方法：
python scripts/training/train_model.py --config configs/default.yaml --gpu
"""

import torch
import argparse
import yaml
from pathlib import Path
import logging
from datetime import datetime

from src.models.networks.actor_critic import ActorCriticNetwork
from src.training.ppo_trainer import PPOTrainer
from src.environment.student_env import StudentEnvironment
from src.data_fusion.data_loader import DataLoader
from src.utils.logger import setup_logger
from src.utils.config import Config

def setup_training_environment(config_path, use_gpu=False):
    """设置训练环境"""
    # 加载配置
    config = Config.from_yaml(config_path)
    
    # 设置设备
    device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
    print(f"🖥️ 使用设备: {device}")
    
    # 设置随机种子
    torch.manual_seed(config.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.training.seed)
    
    # 创建数据加载器
    data_loader = DataLoader(config.data)
    
    # 创建环境
    env = StudentEnvironment(config.environment)
    
    # 创建模型
    model = ActorCriticNetwork(
        state_dim=config.model.state_dim,
        action_dim=config.model.action_dim,
        hidden_dim=config.model.hidden_dim
    ).to(device)
    
    # 创建训练器
    trainer = PPOTrainer(
        model=model,
        env=env,
        config=config.training,
        device=device
    )
    
    return trainer, config

def train_model(trainer, config):
    """训练模型"""
    print("🚀 开始训练...")
    
    # 设置日志
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(f"logs/training/train_{timestamp}")
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logger = setup_logger("training", log_dir / "training.log")
    
    # 训练循环
    best_reward = float('-inf')
    
    for epoch in range(config.training.epochs):
        # 训练一个epoch
        metrics = trainer.train_epoch()
        
        # 记录日志
        logger.info(f"Epoch {epoch+1}/{config.training.epochs}")
        logger.info(f"Average Reward: {metrics['avg_reward']:.4f}")
        logger.info(f"Policy Loss: {metrics['policy_loss']:.4f}")
        logger.info(f"Value Loss: {metrics['value_loss']:.4f}")
        
        # 保存最佳模型
        if metrics['avg_reward'] > best_reward:
            best_reward = metrics['avg_reward']
            checkpoint_path = log_dir / "best_model.pth"
            trainer.save_checkpoint(checkpoint_path)
            logger.info(f"💾 保存最佳模型: {checkpoint_path}")
        
        # 定期保存检查点
        if (epoch + 1) % config.training.save_interval == 0:
            checkpoint_path = log_dir / f"checkpoint_epoch_{epoch+1}.pth"
            trainer.save_checkpoint(checkpoint_path)
    
    print("✅ 训练完成！")
    return log_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PPO模型训练")
    parser.add_argument("--config", required=True, help="配置文件路径")
    parser.add_argument("--gpu", action="store_true", help="使用GPU训练")
    parser.add_argument("--resume", help="恢复训练的检查点路径")
    
    args = parser.parse_args()
    
    # 设置训练环境
    trainer, config = setup_training_environment(args.config, args.gpu)
    
    # 恢复训练（如果指定）
    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"📂 恢复训练: {args.resume}")
    
    # 开始训练
    log_dir = train_model(trainer, config)
    
    print(f"📊 训练日志保存在: {log_dir}")
```

### 4. 评估脚本 (`evaluation/`)

#### `evaluate_model.py`
```python
"""
模型评估脚本
Author: sunsky

功能：
- 加载训练好的模型
- 在测试集上评估性能
- 生成评估报告和可视化
- 计算各种指标

使用方法：
python scripts/evaluation/evaluate_model.py --model checkpoints/best_model.pth --config configs/default.yaml
"""

import torch
import argparse
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from src.models.networks.actor_critic import ActorCriticNetwork
from src.environment.student_env import StudentEnvironment
from src.evaluation.evaluator import ModelEvaluator
from src.utils.config import Config
from src.utils.visualizer import Visualizer

def load_model(model_path, config):
    """加载模型"""
    model = ActorCriticNetwork(
        state_dim=config.model.state_dim,
        action_dim=config.model.action_dim,
        hidden_dim=config.model.hidden_dim
    )
    
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"📂 加载模型: {model_path}")
    return model

def evaluate_performance(model, env, num_episodes=100):
    """评估模型性能"""
    evaluator = ModelEvaluator(model, env)
    
    print(f"🧪 开始评估 ({num_episodes} 个episode)...")
    
    # 运行评估
    results = evaluator.evaluate(num_episodes=num_episodes)
    
    # 计算统计指标
    metrics = {
        'avg_reward': np.mean(results['episode_rewards']),
        'std_reward': np.std(results['episode_rewards']),
        'max_reward': np.max(results['episode_rewards']),
        'min_reward': np.min(results['episode_rewards']),
        'avg_length': np.mean(results['episode_lengths']),
        'success_rate': np.mean(results['success_flags']) if 'success_flags' in results else 0.0
    }
    
    return results, metrics

def generate_visualizations(results, metrics, output_dir):
    """生成可视化图表"""
    visualizer = Visualizer()
    
    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 奖励分布图
    plt.figure(figsize=(10, 6))
    plt.hist(results['episode_rewards'], bins=30, alpha=0.7, edgecolor='black')
    plt.axvline(metrics['avg_reward'], color='red', linestyle='--', 
                label=f'平均奖励: {metrics["avg_reward"]:.2f}')
    plt.xlabel('Episode Reward')
    plt.ylabel('Frequency')
    plt.title('Episode Rewards Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / 'reward_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. 奖励趋势图
    plt.figure(figsize=(12, 6))
    plt.plot(results['episode_rewards'], alpha=0.7)
    
    # 添加移动平均线
    window_size = min(10, len(results['episode_rewards']) // 10)
    if window_size > 1:
        moving_avg = pd.Series(results['episode_rewards']).rolling(window=window_size).mean()
        plt.plot(moving_avg, color='red', linewidth=2, label=f'移动平均 (窗口={window_size})')
    
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('Episode Rewards Over Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / 'reward_trend.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Episode长度分析
    plt.figure(figsize=(10, 6))
    plt.hist(results['episode_lengths'], bins=20, alpha=0.7, edgecolor='black')
    plt.axvline(metrics['avg_length'], color='red', linestyle='--',
                label=f'平均长度: {metrics["avg_length"]:.1f}')
    plt.xlabel('Episode Length')
    plt.ylabel('Frequency')
    plt.title('Episode Lengths Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / 'length_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 可视化图表保存在: {output_dir}")

def generate_report(metrics, results, output_path):
    """生成评估报告"""
    report = f"""
# PPO模型评估报告

## 评估概览
- 评估Episodes: {len(results['episode_rewards'])}
- 评估时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## 性能指标

### 奖励统计
- 平均奖励: {metrics['avg_reward']:.4f}
- 标准差: {metrics['std_reward']:.4f}
- 最大奖励: {metrics['max_reward']:.4f}
- 最小奖励: {metrics['min_reward']:.4f}

### Episode统计
- 平均长度: {metrics['avg_length']:.2f}
- 成功率: {metrics['success_rate']:.2%}

## 详细分析

### 奖励分布
- 中位数: {np.median(results['episode_rewards']):.4f}
- 25%分位数: {np.percentile(results['episode_rewards'], 25):.4f}
- 75%分位数: {np.percentile(results['episode_rewards'], 75):.4f}

### 稳定性分析
- 奖励变异系数: {metrics['std_reward'] / abs(metrics['avg_reward']):.4f}
- 最后10个episode平均奖励: {np.mean(results['episode_rewards'][-10:]):.4f}

## 结论
{'模型表现良好，奖励稳定' if metrics['std_reward'] / abs(metrics['avg_reward']) < 0.5 else '模型表现不稳定，需要进一步优化'}

---
Author: sunsky
生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"📄 评估报告保存在: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PPO模型评估")
    parser.add_argument("--model", required=True, help="模型文件路径")
    parser.add_argument("--config", required=True, help="配置文件路径")
    parser.add_argument("--episodes", type=int, default=100, help="评估episode数量")
    parser.add_argument("--output", default="results/evaluation", help="输出目录")
    
    args = parser.parse_args()
    
    # 加载配置
    config = Config.from_yaml(args.config)
    
    # 加载模型
    model = load_model(args.model, config)
    
    # 创建环境
    env = StudentEnvironment(config.environment)
    
    # 评估模型
    results, metrics = evaluate_performance(model, env, args.episodes)
    
    # 创建输出目录
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 生成可视化
    generate_visualizations(results, metrics, output_dir)
    
    # 生成报告
    generate_report(metrics, results, output_dir / "evaluation_report.md")
    
    # 打印结果摘要
    print("\n📊 评估结果摘要:")
    print(f"平均奖励: {metrics['avg_reward']:.4f} ± {metrics['std_reward']:.4f}")
    print(f"最大奖励: {metrics['max_reward']:.4f}")
    print(f"平均Episode长度: {metrics['avg_length']:.2f}")
    print(f"成功率: {metrics['success_rate']:.2%}")
```

## 🔧 使用指南

### 1. 快速开始
```bash
# 1. 环境初始化
python scripts/setup/setup_environment.py

# 2. 安装依赖
python scripts/setup/install_dependencies.py --gpu --dev

# 3. 数据预处理
python scripts/data/preprocess_data.py --input data/raw --output data/processed

# 4. 模型训练
python scripts/training/train_model.py --config configs/default.yaml --gpu

# 5. 模型评估
python scripts/evaluation/evaluate_model.py --model checkpoints/best_model.pth --config configs/default.yaml
```

### 2. 批量实验
```bash
# 超参数搜索
python scripts/training/hyperparameter_search.py --config configs/search_space.yaml

# 批量实验运行
python scripts/batch/run_experiments.py --experiment-dir experiments/

# 结果对比分析
python scripts/evaluation/compare_models.py --models-dir checkpoints/experiments/
```

### 3. 部署流程
```bash
# 模型导出
python scripts/deployment/export_model.py --model checkpoints/best_model.pth --format onnx

# Docker构建
python scripts/deployment/build_docker.py --tag ppo-model:latest

# 云端部署
python scripts/deployment/deploy_cloud.py --platform aws --config configs/deployment.yaml
```

## 📋 脚本参数说明

### 通用参数
- `--config`: 配置文件路径
- `--gpu`: 使用GPU加速
- `--verbose`: 详细输出模式
- `--output`: 输出目录
- `--help`: 显示帮助信息

### 训练参数
- `--resume`: 恢复训练检查点
- `--epochs`: 训练轮数
- `--batch-size`: 批大小
- `--learning-rate`: 学习率

### 评估参数
- `--model`: 模型文件路径
- `--episodes`: 评估episode数量
- `--metrics`: 计算的指标类型
- `--visualize`: 生成可视化图表

## 🛠️ 自定义脚本

### 创建新脚本模板
```python
"""
脚本功能描述
Author: sunsky

功能：
- 功能点1
- 功能点2
- 功能点3

使用方法：
python scripts/category/script_name.py --param1 value1 --param2 value2
"""

import argparse
import logging
from pathlib import Path

def setup_logging(verbose=False):
    """设置日志"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="脚本描述")
    parser.add_argument("--param1", required=True, help="参数1说明")
    parser.add_argument("--param2", default="default_value", help="参数2说明")
    parser.add_argument("--verbose", action="store_true", help="详细输出")
    
    args = parser.parse_args()
    
    setup_logging(args.verbose)
    
    # 脚本逻辑
    logging.info("🚀 开始执行脚本...")
    
    # TODO: 实现具体功能
    
    logging.info("✅ 脚本执行完成！")

if __name__ == "__main__":
    main()
```

## 📊 脚本监控

### 执行日志
所有脚本执行都会生成日志，保存在 `logs/scripts/` 目录下：
- 执行时间和参数
- 执行状态和错误信息
- 性能指标和资源使用

### 性能监控
```python
# 在脚本中添加性能监控
import time
import psutil
import functools

def monitor_performance(func):
    """性能监控装饰器"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        start_memory = psutil.Process().memory_info().rss / 1024 / 1024
        
        result = func(*args, **kwargs)
        
        end_time = time.time()
        end_memory = psutil.Process().memory_info().rss / 1024 / 1024
        
        print(f"⏱️ 执行时间: {end_time - start_time:.2f}s")
        print(f"💾 内存使用: {end_memory - start_memory:.2f}MB")
        
        return result
    return wrapper
```

## 👥 作者信息

**Author:** sunsky  
**创建时间:** 2025年1月  
**最后更新:** 2025年1月

## 📋 TODO

- [ ] 添加更多自动化脚本
- [ ] 实现脚本执行状态监控
- [ ] 添加脚本依赖检查
- [ ] 集成CI/CD流水线脚本
- [ ] 添加脚本性能优化工具