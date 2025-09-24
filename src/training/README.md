# 训练模块 (training/)

## 模块功能

实现PPO算法的训练逻辑，包括核心算法、优化器配置、学习率调度和课程学习策略。

## 目录结构

```
training/
├── __init__.py              # 模块初始化
├── algorithms/              # 算法实现
│   ├── __init__.py
│   ├── ppo_algorithm.py     # PPO核心算法
│   ├── ppo_trainer.py       # PPO训练器
│   └── curriculum_learning.py # 课程学习
├── optimizers/              # 优化器配置
│   ├── __init__.py
│   ├── adam_optimizer.py    # Adam优化器
│   ├── scheduler.py         # 学习率调度器
│   └── gradient_utils.py    # 梯度工具
└── trainer.py               # 主训练器
```

## 核心算法实现

### 1. PPO算法
```python
class PPOAlgorithm:
    """PPO (Proximal Policy Optimization) 算法实现"""
    
    def __init__(self, model, optimizer, config):
        """
        Args:
            model: Actor-Critic网络
            optimizer: 优化器
            config: 训练配置
        """
        self.clip_ratio = config.get('clip_ratio', 0.2)
        self.value_loss_coef = config.get('value_loss_coef', 0.5)
        self.entropy_coef = config.get('entropy_coef', 0.01)
```

### 2. PPO损失函数
```python
def compute_ppo_loss(self, states, actions, old_log_probs, 
                     advantages, returns):
    """
    计算PPO损失函数
    
    Loss = Policy_Loss + Value_Loss + Entropy_Loss
    
    Policy_Loss = -min(ratio * advantage, 
                      clip(ratio, 1-ε, 1+ε) * advantage)
    Value_Loss = MSE(V(s), returns)
    Entropy_Loss = -entropy_coefficient * entropy
    """
```

## 训练流程

### 主训练循环
```python
class PPOTrainer:
    """PPO训练器主类"""
    
    def train(self, num_epochs: int):
        """主训练循环"""
        for epoch in range(num_epochs):
            # 1. 数据收集阶段
            trajectories = self.collect_trajectories()
            
            # 2. 优势估计
            advantages = self.compute_advantages(trajectories)
            
            # 3. 策略更新
            for _ in range(self.ppo_epochs):
                loss = self.update_policy(trajectories, advantages)
            
            # 4. 记录和评估
            self.log_metrics(epoch, loss)
            
            # 5. 模型保存
            if epoch % self.save_interval == 0:
                self.save_checkpoint(epoch)
```

### 数据收集
```python
def collect_trajectories(self, num_steps: int = 2048):
    """收集训练轨迹数据"""
    trajectories = []
    
    for _ in range(num_steps):
        # 环境交互
        action = self.model.get_action(state)
        next_state, reward, done, info = self.env.step(action)
        
        # 存储经验
        trajectories.append({
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done,
            'log_prob': log_prob,
            'value': value
        })
        
        if done:
            state = self.env.reset()
    
    return trajectories
```

## 优势估计

### GAE (Generalized Advantage Estimation)
```python
def compute_gae_advantages(self, trajectories, gamma=0.99, lambda_=0.95):
    """
    计算GAE优势估计
    
    δ_t = r_t + γV(s_{t+1}) - V(s_t)
    A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
    """
    advantages = []
    returns = []
    
    for traj in reversed(trajectories):
        if traj['done']:
            next_value = 0
        else:
            next_value = self.model.get_value(traj['next_state'])
        
        delta = traj['reward'] + gamma * next_value - traj['value']
        advantage = delta + gamma * lambda_ * advantage
        
        advantages.insert(0, advantage)
        returns.insert(0, advantage + traj['value'])
    
    return advantages, returns
```

## 课程学习策略

### 难度递增训练
```python
class CurriculumLearning:
    """课程学习实现"""
    
    def __init__(self, stages_config):
        """
        定义训练阶段和难度递增策略
        
        stages_config = [
            {"name": "basic", "episodes": 1000, "difficulty": 0.3},
            {"name": "intermediate", "episodes": 2000, "difficulty": 0.6},
            {"name": "advanced", "episodes": 3000, "difficulty": 1.0}
        ]
        """
        
    def get_current_stage(self, episode: int):
        """根据当前episode获取训练阶段"""
        
    def adjust_environment_difficulty(self, stage: Dict):
        """调整环境难度参数"""
```

## 训练配置

### PPO超参数
```yaml
ppo:
  # 核心参数
  clip_ratio: 0.2              # PPO裁剪比率
  ppo_epochs: 4                # 每次更新的epoch数
  batch_size: 64               # 批大小
  mini_batch_size: 32          # 小批大小
  
  # 损失函数权重
  value_loss_coef: 0.5         # 价值损失系数
  entropy_coef: 0.01           # 熵损失系数
  
  # GAE参数
  gamma: 0.99                  # 折扣因子
  gae_lambda: 0.95             # GAE lambda参数
  
  # 梯度处理
  max_grad_norm: 0.5           # 梯度裁剪阈值
  
  # 数据收集
  n_steps: 2048                # 每次收集的步数
  n_envs: 8                    # 并行环境数量
```

### 优化器配置
```yaml
optimizer:
  type: "adam"                 # 优化器类型
  lr: 3e-4                     # 学习率
  eps: 1e-5                    # Adam epsilon
  weight_decay: 0.0            # 权重衰减
  
  # 学习率调度
  scheduler:
    type: "linear"             # linear, cosine, exponential
    warmup_steps: 1000         # 预热步数
    decay_steps: 100000        # 衰减步数
    min_lr: 1e-6               # 最小学习率
```

### 课程学习配置
```yaml
curriculum:
  enabled: true
  stages:
    - name: "basic"
      episodes: 1000
      difficulty: 0.3
      reward_scale: 1.0
    - name: "intermediate"
      episodes: 2000
      difficulty: 0.6
      reward_scale: 0.8
    - name: "advanced"
      episodes: 3000
      difficulty: 1.0
      reward_scale: 0.6
```

## 使用示例

### 基础训练
```python
from src.training import PPOTrainer
from src.models import ActorCritic
from src.environment import StudentEnvironment

# 创建环境和模型
env = StudentEnvironment(config)
model = ActorCritic(state_dim=22, continuous_action_dim=3, 
                   discrete_action_dims=[4, 3, 3])

# 创建训练器
trainer = PPOTrainer(
    model=model,
    env=env,
    config=training_config
)

# 开始训练
trainer.train(num_epochs=1000)
```

### 分布式训练
```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

# 初始化分布式训练
dist.init_process_group(backend='nccl')

# 包装模型
model = DistributedDataParallel(model)

# 分布式训练器
trainer = DistributedPPOTrainer(
    model=model,
    env=env,
    config=training_config
)
```

## 训练监控

### 关键指标
```python
# 训练指标
metrics = {
    "policy_loss": policy_loss.item(),
    "value_loss": value_loss.item(),
    "entropy_loss": entropy_loss.item(),
    "total_loss": total_loss.item(),
    
    # 性能指标
    "episode_reward": episode_reward,
    "episode_length": episode_length,
    "success_rate": success_rate,
    
    # 学习指标
    "learning_rate": current_lr,
    "grad_norm": grad_norm,
    "kl_divergence": kl_div,
    "clip_fraction": clip_fraction
}
```

### 日志记录
```python
# TensorBoard记录
writer.add_scalar('Loss/Policy', policy_loss, step)
writer.add_scalar('Loss/Value', value_loss, step)
writer.add_scalar('Performance/Reward', episode_reward, step)

# WandB记录
wandb.log({
    "epoch": epoch,
    "policy_loss": policy_loss,
    "episode_reward": episode_reward,
    "learning_rate": current_lr
})
```

## 性能优化

### 训练加速
1. **混合精度训练**: 使用AMP减少内存使用
2. **梯度累积**: 模拟大批量训练
3. **并行环境**: 多进程数据收集
4. **模型编译**: 使用torch.compile加速

### 内存优化
```python
# 梯度检查点
model = torch.utils.checkpoint.checkpoint_sequential(model, segments=2)

# 内存清理
if step % 100 == 0:
    torch.cuda.empty_cache()
```

## 实验管理

### 超参数搜索
```python
import optuna

def objective(trial):
    # 超参数采样
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-2)
    clip_ratio = trial.suggest_uniform('clip_ratio', 0.1, 0.3)
    
    # 训练和评估
    trainer = PPOTrainer(lr=lr, clip_ratio=clip_ratio)
    performance = trainer.train_and_evaluate()
    
    return performance

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=100)
```

### 模型检查点
```python
# 自动保存最佳模型
if current_performance > best_performance:
    best_performance = current_performance
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'performance': best_performance,
        'config': config
    }, 'checkpoints/best_model.pth')
```

## 作者信息
- **Author**: sunsky
- **算法实现**: 基于PPO论文和Stable-Baselines3
- **优化策略**: 结合深度强化学习最佳实践

## TODO
- [ ] 添加PPO-Clip变体支持
- [ ] 实现优先经验回放
- [ ] 优化分布式训练性能
- [ ] 添加自适应超参数调整