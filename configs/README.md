# 配置文件目录 (configs/)

## 目录功能

存储项目的所有配置文件，包括训练配置、评估配置、模型配置和环境配置等，支持YAML和JSON格式。

## 目录结构

```
configs/
├── training/                # 训练配置
│   ├── default.yaml         # 默认训练配置
│   ├── curriculum.yaml      # 课程学习配置
│   ├── distributed.yaml     # 分布式训练配置
│   └── hyperparameter_search.yaml  # 超参数搜索配置
├── evaluation/              # 评估配置
│   ├── default.yaml         # 默认评估配置
│   ├── benchmark.yaml       # 基准测试配置
│   └── ablation.yaml        # 消融实验配置
├── model/                   # 模型配置
│   ├── actor_critic.yaml    # Actor-Critic网络配置
│   ├── feature_extractor.yaml  # 特征提取器配置
│   └── network_architectures.yaml  # 网络架构配置
├── environment/             # 环境配置
│   ├── student_env.yaml     # 学生环境配置
│   ├── reward_function.yaml # 奖励函数配置
│   └── state_space.yaml     # 状态空间配置
├── data/                    # 数据配置
│   ├── datasets.yaml        # 数据集配置
│   ├── preprocessing.yaml   # 预处理配置
│   └── augmentation.yaml    # 数据增强配置
└── logging/                 # 日志配置
    ├── tensorboard.yaml     # TensorBoard配置
    ├── wandb.yaml          # WandB配置
    └── file_logging.yaml   # 文件日志配置
```

## 核心配置文件

### 1. 默认训练配置 (training/default.yaml)
```yaml
# PPO算法训练配置
experiment:
  name: "ppo_student_optimization"
  version: "v1.0"
  description: "基于六个学生数据集的PPO算法优化实验"
  author: "sunsky"
  
# PPO算法参数
ppo:
  # 核心超参数
  learning_rate: 3.0e-4
  gamma: 0.99                  # 折扣因子
  gae_lambda: 0.95            # GAE参数
  clip_epsilon: 0.2           # PPO裁剪参数
  entropy_coef: 0.01          # 熵系数
  value_loss_coef: 0.5        # 价值损失系数
  
  # 训练参数
  batch_size: 64
  mini_batch_size: 16
  epochs_per_update: 4
  max_grad_norm: 0.5          # 梯度裁剪
  
  # 经验收集
  rollout_steps: 2048
  num_envs: 8                 # 并行环境数量
  
# 网络架构
network:
  # 特征提取器
  feature_extractor:
    hidden_dims: [256, 256, 128]
    activation: "relu"
    dropout: 0.1
    batch_norm: true
  
  # Actor网络
  actor:
    hidden_dims: [128, 64]
    activation: "tanh"
    output_activation: "softmax"
  
  # Critic网络
  critic:
    hidden_dims: [128, 64]
    activation: "relu"
    output_dim: 1

# 优化器配置
optimizer:
  type: "adam"
  lr: 3.0e-4
  eps: 1.0e-5
  weight_decay: 0.0
  
# 学习率调度
lr_scheduler:
  type: "linear"              # linear, cosine, exponential
  warmup_steps: 1000
  total_steps: 100000
  min_lr: 1.0e-6

# 训练控制
training:
  max_episodes: 10000
  max_steps: 1000000
  save_interval: 1000         # 保存间隔
  eval_interval: 500          # 评估间隔
  log_interval: 100           # 日志间隔
  
  # 早停策略
  early_stopping:
    enabled: true
    patience: 20
    min_delta: 0.01
    monitor: "episode_reward"
    mode: "max"

# 环境配置
environment:
  name: "StudentOptimizationEnv"
  max_episode_steps: 200
  reward_threshold: 100.0
  
# 随机种子
seed: 42

# 设备配置
device: "auto"               # auto, cpu, cuda, cuda:0
mixed_precision: true        # 混合精度训练
```

### 2. 课程学习配置 (training/curriculum.yaml)
```yaml
# 课程学习配置
curriculum_learning:
  enabled: true
  strategy: "progressive"     # progressive, adaptive, manual
  
  # 课程阶段
  stages:
    - name: "basic_optimization"
      description: "基础优化阶段"
      duration_episodes: 2000
      difficulty_level: 0.3
      success_threshold: 0.7
      
      # 环境配置
      environment:
        max_episode_steps: 100
        reward_scale: 1.0
        noise_level: 0.1
        
      # PPO参数调整
      ppo_overrides:
        learning_rate: 5.0e-4
        clip_epsilon: 0.3
        entropy_coef: 0.02
    
    - name: "intermediate_optimization"
      description: "中级优化阶段"
      duration_episodes: 3000
      difficulty_level: 0.6
      success_threshold: 0.8
      
      environment:
        max_episode_steps: 150
        reward_scale: 1.0
        noise_level: 0.05
        
      ppo_overrides:
        learning_rate: 3.0e-4
        clip_epsilon: 0.2
        entropy_coef: 0.01
    
    - name: "advanced_optimization"
      description: "高级优化阶段"
      duration_episodes: 5000
      difficulty_level: 1.0
      success_threshold: 0.9
      
      environment:
        max_episode_steps: 200
        reward_scale: 1.0
        noise_level: 0.0
        
      ppo_overrides:
        learning_rate: 1.0e-4
        clip_epsilon: 0.1
        entropy_coef: 0.005

# 自适应课程学习
adaptive_curriculum:
  # 性能监控
  performance_window: 100     # 性能评估窗口
  promotion_threshold: 0.85   # 晋级阈值
  demotion_threshold: 0.6     # 降级阈值
  
  # 难度调整
  difficulty_adjustment:
    step_size: 0.1
    min_difficulty: 0.1
    max_difficulty: 1.0
```

### 3. 模型架构配置 (model/actor_critic.yaml)
```yaml
# Actor-Critic网络架构配置
model_architecture:
  name: "PPOActorCritic"
  version: "v2.0"
  
# 输入配置
input:
  state_dim: 42               # 状态维度（基于六个数据集特征）
  action_dim: 10              # 动作维度
  
# 特征提取器
feature_extractor:
  type: "mlp"                 # mlp, cnn, transformer
  
  # MLP配置
  mlp:
    hidden_dims: [256, 256, 128]
    activation: "relu"
    dropout: 0.1
    batch_norm: true
    layer_norm: false
    
  # 注意力机制
  attention:
    enabled: true
    num_heads: 4
    embed_dim: 128
    dropout: 0.1

# Actor网络
actor:
  type: "categorical"         # categorical, gaussian, beta
  
  # 网络结构
  network:
    hidden_dims: [128, 64]
    activation: "tanh"
    dropout: 0.0
    
  # 输出层
  output:
    activation: "softmax"
    temperature: 1.0          # 温度参数
    
  # 策略配置
  policy:
    exploration_noise: 0.1
    action_bound_method: "clip"  # clip, tanh

# Critic网络
critic:
  type: "value"               # value, q_value, advantage
  
  # 网络结构
  network:
    hidden_dims: [128, 64]
    activation: "relu"
    dropout: 0.0
    
  # 输出层
  output:
    activation: "linear"
    
  # 价值函数配置
  value_function:
    normalize_advantages: true
    advantage_estimation: "gae"  # gae, td, monte_carlo

# 网络初始化
initialization:
  # 权重初始化
  weight_init: "xavier_uniform"  # xavier_uniform, xavier_normal, kaiming_uniform
  bias_init: "zeros"
  
  # 特殊层初始化
  policy_head_init: "small_uniform"  # 策略头小初始化
  value_head_init: "xavier_uniform"
  
  # 初始化参数
  init_params:
    gain: 1.0
    std: 0.01

# 正则化
regularization:
  # Dropout
  dropout:
    enabled: true
    rate: 0.1
    
  # 权重衰减
  weight_decay: 1.0e-4
  
  # 梯度裁剪
  gradient_clipping:
    enabled: true
    max_norm: 0.5
    norm_type: 2

# 优化配置
optimization:
  # 共享参数
  shared_backbone: true       # Actor和Critic共享特征提取器
  
  # 分离优化
  separate_optimizers: false  # 是否使用分离的优化器
  
  # 学习率
  actor_lr: 3.0e-4
  critic_lr: 3.0e-4
```

### 4. 环境配置 (environment/student_env.yaml)
```yaml
# 学生优化环境配置
environment:
  name: "StudentOptimizationEnvironment"
  version: "v1.0"
  description: "基于六个学生数据集的强化学习环境"

# 数据集配置
datasets:
  # 数据集列表
  dataset_list:
    - name: "student_performance"
      path: "data/raw/student_performance.csv"
      weight: 0.2
      features: ["study_time", "failures", "absences", "G1", "G2"]
      target: "G3"
      
    - name: "student_dropout"
      path: "data/raw/student_dropout.csv"
      weight: 0.15
      features: ["age", "gender", "scholarship", "grade", "semester"]
      target: "dropout"
      
    - name: "student_mental_health"
      path: "data/raw/student_mental_health.csv"
      weight: 0.15
      features: ["anxiety", "depression", "panic_attack", "treatment"]
      target: "mental_health_score"
      
    - name: "online_learning"
      path: "data/raw/online_learning.csv"
      weight: 0.2
      features: ["login_frequency", "video_watched", "assignment_completed"]
      target: "final_grade"
      
    - name: "student_engagement"
      path: "data/raw/student_engagement.csv"
      weight: 0.15
      features: ["participation", "interaction", "collaboration"]
      target: "engagement_score"
      
    - name: "academic_success"
      path: "data/raw/academic_success.csv"
      weight: 0.15
      features: ["gpa", "credits", "extracurricular", "internship"]
      target: "graduation_rate"

# 状态空间配置
state_space:
  # 状态维度
  dimension: 42
  
  # 状态组成
  components:
    - name: "academic_features"
      size: 15
      description: "学术表现特征"
      normalization: "minmax"
      
    - name: "behavioral_features"
      size: 12
      description: "行为特征"
      normalization: "standard"
      
    - name: "psychological_features"
      size: 8
      description: "心理健康特征"
      normalization: "robust"
      
    - name: "engagement_features"
      size: 7
      description: "参与度特征"
      normalization: "quantile"
  
  # 状态预处理
  preprocessing:
    missing_value_strategy: "mean"  # mean, median, mode, drop
    outlier_detection: "iqr"        # iqr, zscore, isolation_forest
    feature_scaling: true
    feature_selection: false

# 动作空间配置
action_space:
  # 动作类型
  type: "discrete"            # discrete, continuous, multi_discrete
  
  # 离散动作空间
  discrete:
    num_actions: 10
    action_meanings:
      0: "增加学习时间"
      1: "减少学习时间"
      2: "提高课堂参与度"
      3: "增加在线学习"
      4: "改善心理健康"
      5: "加强同伴互动"
      6: "优化学习方法"
      7: "增加实践活动"
      8: "寻求学术支持"
      9: "保持现状"
  
  # 动作约束
  constraints:
    max_actions_per_episode: 200
    action_cooldown: 0        # 动作冷却时间
    forbidden_sequences: []   # 禁止的动作序列

# 奖励函数配置
reward_function:
  # 奖励组成
  components:
    - name: "academic_improvement"
      weight: 0.4
      type: "continuous"
      range: [-10, 10]
      
    - name: "behavioral_change"
      weight: 0.25
      type: "continuous"
      range: [-5, 5]
      
    - name: "mental_health_improvement"
      weight: 0.2
      type: "continuous"
      range: [-5, 5]
      
    - name: "engagement_increase"
      weight: 0.15
      type: "continuous"
      range: [-3, 3]
  
  # 奖励计算
  calculation:
    method: "weighted_sum"    # weighted_sum, product, max
    normalization: true
    clipping: [-20, 20]
    
  # 稀疏奖励
  sparse_rewards:
    enabled: true
    milestones:
      - threshold: 0.7
        reward: 50
        description: "达到良好表现"
      - threshold: 0.85
        reward: 100
        description: "达到优秀表现"
      - threshold: 0.95
        reward: 200
        description: "达到卓越表现"

# 环境动态
dynamics:
  # 状态转移
  state_transition:
    noise_level: 0.05         # 状态转移噪声
    temporal_correlation: 0.8  # 时间相关性
    
  # 环境随机性
  randomness:
    initial_state_variance: 0.1
    reward_noise: 0.02
    action_effectiveness_variance: 0.1

# 终止条件
termination:
  # 最大步数
  max_steps: 200
  
  # 早期终止条件
  early_termination:
    enabled: true
    conditions:
      - type: "performance_threshold"
        threshold: 0.95
        description: "达到卓越表现"
      - type: "no_improvement"
        patience: 50
        min_improvement: 0.01
        description: "长期无改善"
      - type: "negative_trend"
        window: 20
        threshold: -0.1
        description: "持续负向趋势"

# 环境验证
validation:
  # 数据完整性检查
  data_integrity:
    check_missing_values: true
    check_data_types: true
    check_value_ranges: true
    
  # 环境一致性检查
  consistency_checks:
    state_space_consistency: true
    action_space_consistency: true
    reward_function_consistency: true
    
  # 性能基准
  performance_benchmarks:
    random_policy_baseline: true
    expert_policy_comparison: false
```

### 5. 日志配置 (logging/tensorboard.yaml)
```yaml
# TensorBoard日志配置
tensorboard:
  # 基础配置
  enabled: true
  log_dir: "logs/tensorboard"
  comment: "PPO_Student_Optimization"
  
  # 日志记录间隔
  logging_intervals:
    scalar_interval: 100      # 标量指标记录间隔
    histogram_interval: 1000  # 直方图记录间隔
    image_interval: 500       # 图像记录间隔
    
  # 标量指标
  scalars:
    # 训练指标
    training:
      - "episode_reward"
      - "episode_length"
      - "policy_loss"
      - "value_loss"
      - "entropy_loss"
      - "total_loss"
      - "learning_rate"
      - "clip_fraction"
      - "kl_divergence"
      - "explained_variance"
      
    # 环境指标
    environment:
      - "academic_improvement"
      - "behavioral_change"
      - "mental_health_score"
      - "engagement_level"
      - "success_rate"
      
    # 性能指标
    performance:
      - "fps"
      - "memory_usage"
      - "gpu_utilization"
      - "training_time"
  
  # 直方图记录
  histograms:
    # 网络参数
    network_parameters:
      - "actor.weight"
      - "actor.bias"
      - "critic.weight"
      - "critic.bias"
      - "feature_extractor.weight"
      
    # 梯度信息
    gradients:
      - "actor.grad"
      - "critic.grad"
      - "feature_extractor.grad"
      
    # 激活值
    activations:
      - "feature_extractor.output"
      - "actor.hidden"
      - "critic.hidden"
  
  # 图像记录
  images:
    # 训练曲线
    training_curves:
      enabled: true
      update_interval: 1000
      
    # 网络结构图
    network_graph:
      enabled: true
      log_once: true
      
    # 注意力可视化
    attention_maps:
      enabled: true
      update_interval: 2000
  
  # 文本记录
  text:
    # 超参数
    hyperparameters:
      enabled: true
      log_once: true
      
    # 实验配置
    experiment_config:
      enabled: true
      log_once: true
      
    # 模型架构
    model_summary:
      enabled: true
      log_once: true

# 自定义仪表板
custom_dashboard:
  # 布局配置
  layout:
    - name: "Training Overview"
      charts:
        - "episode_reward"
        - "policy_loss"
        - "value_loss"
        - "learning_rate"
        
    - name: "Environment Metrics"
      charts:
        - "academic_improvement"
        - "behavioral_change"
        - "mental_health_score"
        - "engagement_level"
        
    - name: "Performance Analysis"
      charts:
        - "fps"
        - "memory_usage"
        - "success_rate"
        - "clip_fraction"
  
  # 刷新设置
  refresh_interval: 30        # 秒
  auto_reload: true
```

## 配置文件使用指南

### 1. 配置加载
```python
from src.utils.config import Config

# 加载默认训练配置
config = Config("configs/training/default.yaml")
training_config = config.get_config()

# 合并多个配置文件
base_config = Config("configs/training/default.yaml")
model_config = Config("configs/model/actor_critic.yaml")
merged_config = base_config.merge(model_config)
```

### 2. 配置验证
```python
# 配置完整性验证
is_valid = config.validate_config()
if not is_valid:
    print("配置文件存在问题，请检查必要参数")

# 配置兼容性检查
compatibility_check = config.check_compatibility()
```

### 3. 动态配置更新
```python
# 运行时配置更新
config.update_parameter("ppo.learning_rate", 1e-4)
config.update_parameter("training.max_episodes", 20000)

# 保存更新后的配置
config.save_config("configs/training/updated_config.yaml")
```

## 配置最佳实践

### 1. 配置文件组织
- **分层管理**: 按功能模块组织配置文件
- **版本控制**: 为重要配置添加版本标识
- **文档说明**: 为每个参数添加详细注释
- **默认值**: 为所有参数提供合理默认值

### 2. 参数调优策略
- **超参数搜索**: 使用配置文件定义搜索空间
- **实验追踪**: 记录每次实验的配置参数
- **配置备份**: 保存最佳性能的配置文件
- **渐进调优**: 从粗调到细调的参数优化策略

### 3. 环境适配
- **开发环境**: 快速迭代的轻量级配置
- **测试环境**: 全面验证的标准配置
- **生产环境**: 高性能优化的部署配置
- **调试环境**: 详细日志的调试配置

## 作者信息
- **Author**: sunsky
- **配置设计**: 基于PPO算法和学生数据优化需求
- **维护说明**: 定期更新配置模板和最佳实践

## TODO
- [ ] 添加自动超参数调优配置
- [ ] 实现配置文件热重载
- [ ] 优化分布式训练配置
- [ ] 添加A/B测试配置支持