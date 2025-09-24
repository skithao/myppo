# 评估模块 (evaluation/)

## 模块功能

提供全面的模型评估和分析功能，包括性能指标计算、结果可视化、对比分析和统计报告生成。

## 目录结构

```
evaluation/
├── __init__.py              # 模块初始化
├── metrics/                 # 评估指标
│   ├── __init__.py
│   ├── performance_metrics.py  # 性能指标
│   ├── stability_metrics.py    # 稳定性指标
│   └── efficiency_metrics.py   # 效率指标
├── visualization/           # 可视化模块
│   ├── __init__.py
│   ├── training_plots.py    # 训练过程可视化
│   ├── performance_plots.py # 性能分析图表
│   └── comparison_plots.py  # 对比分析图表
└── evaluator.py            # 主评估器
```

## 核心评估指标

### 1. 性能指标 (Performance Metrics)
```python
class PerformanceMetrics:
    """性能评估指标"""
    
    def episode_reward(self, rewards: List[float]) -> Dict[str, float]:
        """回合奖励统计"""
        return {
            "mean_reward": np.mean(rewards),
            "std_reward": np.std(rewards),
            "max_reward": np.max(rewards),
            "min_reward": np.min(rewards),
            "median_reward": np.median(rewards)
        }
    
    def success_rate(self, episodes: List[Dict]) -> float:
        """成功率计算 (达到目标的回合比例)"""
        
    def convergence_speed(self, rewards: List[float]) -> int:
        """收敛速度 (达到稳定性能所需的回合数)"""
        
    def sample_efficiency(self, rewards: List[float], 
                         samples: List[int]) -> float:
        """样本效率 (单位样本的性能提升)"""
```

### 2. 稳定性指标 (Stability Metrics)
```python
class StabilityMetrics:
    """稳定性评估指标"""
    
    def performance_variance(self, rewards: List[float]) -> float:
        """性能方差 - 衡量训练稳定性"""
        
    def policy_consistency(self, actions: List[np.ndarray]) -> float:
        """策略一致性 - 相似状态下动作的一致性"""
        
    def value_function_stability(self, values: List[float]) -> float:
        """价值函数稳定性"""
        
    def catastrophic_forgetting(self, old_performance: float, 
                              new_performance: float) -> float:
        """灾难性遗忘检测"""
```

### 3. 效率指标 (Efficiency Metrics)
```python
class EfficiencyMetrics:
    """效率评估指标"""
    
    def training_time_efficiency(self, training_time: float, 
                               final_performance: float) -> float:
        """训练时间效率"""
        
    def memory_efficiency(self, memory_usage: List[float]) -> Dict:
        """内存使用效率"""
        
    def computational_efficiency(self, flops: int, 
                               performance: float) -> float:
        """计算效率"""
        
    def data_efficiency(self, num_samples: int, 
                       performance: float) -> float:
        """数据效率"""
```

## 评估流程

### 主评估器
```python
class ModelEvaluator:
    """模型评估器主类"""
    
    def __init__(self, model, env, config):
        self.model = model
        self.env = env
        self.config = config
        
        # 初始化指标计算器
        self.perf_metrics = PerformanceMetrics()
        self.stab_metrics = StabilityMetrics()
        self.eff_metrics = EfficiencyMetrics()
    
    def comprehensive_evaluation(self, num_episodes: int = 100) -> Dict:
        """全面评估"""
        results = {}
        
        # 1. 性能评估
        results['performance'] = self.evaluate_performance(num_episodes)
        
        # 2. 稳定性评估
        results['stability'] = self.evaluate_stability(num_episodes)
        
        # 3. 效率评估
        results['efficiency'] = self.evaluate_efficiency()
        
        # 4. 生成报告
        report = self.generate_evaluation_report(results)
        
        return results, report
```

### 性能评估
```python
def evaluate_performance(self, num_episodes: int) -> Dict:
    """性能评估"""
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    
    for episode in range(num_episodes):
        obs, _ = self.env.reset()
        episode_reward = 0
        episode_length = 0
        
        while True:
            # 获取动作
            with torch.no_grad():
                action = self.model.get_action(obs, deterministic=True)
            
            # 环境交互
            obs, reward, terminated, truncated, info = self.env.step(action)
            episode_reward += reward
            episode_length += 1
            
            if terminated or truncated:
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        # 成功判定 (基于奖励阈值或任务完成标志)
        if episode_reward > self.config.get('success_threshold', 0):
            success_count += 1
    
    return {
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'success_rate': success_count / num_episodes,
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards)
    }
```

## 可视化分析

### 训练过程可视化
```python
class TrainingPlots:
    """训练过程可视化"""
    
    def plot_learning_curve(self, rewards: List[float], 
                           save_path: str = None):
        """学习曲线"""
        plt.figure(figsize=(12, 6))
        
        # 原始奖励曲线
        plt.subplot(1, 2, 1)
        plt.plot(rewards, alpha=0.3, color='blue', label='Episode Reward')
        
        # 滑动平均
        window_size = min(100, len(rewards) // 10)
        smoothed = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        plt.plot(range(window_size-1, len(rewards)), smoothed, 
                color='red', linewidth=2, label=f'Moving Average ({window_size})')
        
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.title('Learning Curve')
        plt.legend()
        plt.grid(True)
        
        # 奖励分布
        plt.subplot(1, 2, 2)
        plt.hist(rewards, bins=50, alpha=0.7, color='green')
        plt.xlabel('Reward')
        plt.ylabel('Frequency')
        plt.title('Reward Distribution')
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_loss_curves(self, losses: Dict[str, List[float]]):
        """损失函数曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 策略损失
        axes[0, 0].plot(losses['policy_loss'])
        axes[0, 0].set_title('Policy Loss')
        axes[0, 0].set_xlabel('Update Step')
        axes[0, 0].grid(True)
        
        # 价值损失
        axes[0, 1].plot(losses['value_loss'])
        axes[0, 1].set_title('Value Loss')
        axes[0, 1].set_xlabel('Update Step')
        axes[0, 1].grid(True)
        
        # 熵损失
        axes[1, 0].plot(losses['entropy_loss'])
        axes[1, 0].set_title('Entropy Loss')
        axes[1, 0].set_xlabel('Update Step')
        axes[1, 0].grid(True)
        
        # 总损失
        axes[1, 1].plot(losses['total_loss'])
        axes[1, 1].set_title('Total Loss')
        axes[1, 1].set_xlabel('Update Step')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.show()
```

### 性能分析图表
```python
class PerformancePlots:
    """性能分析可视化"""
    
    def plot_performance_radar(self, metrics: Dict[str, float]):
        """性能雷达图"""
        categories = list(metrics.keys())
        values = list(metrics.values())
        
        # 标准化到0-1范围
        normalized_values = [(v - min(values)) / (max(values) - min(values)) 
                           for v in values]
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False)
        angles = np.concatenate((angles, [angles[0]]))
        normalized_values = normalized_values + [normalized_values[0]]
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        ax.plot(angles, normalized_values, 'o-', linewidth=2, label='Performance')
        ax.fill(angles, normalized_values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.set_title('Performance Radar Chart', size=16, y=1.1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
        
        plt.show()
    
    def plot_action_distribution(self, actions: np.ndarray):
        """动作分布分析"""
        if actions.ndim == 2:
            n_actions = actions.shape[1]
            fig, axes = plt.subplots(1, n_actions, figsize=(5*n_actions, 4))
            
            for i in range(n_actions):
                axes[i].hist(actions[:, i], bins=30, alpha=0.7)
                axes[i].set_title(f'Action {i} Distribution')
                axes[i].set_xlabel('Action Value')
                axes[i].set_ylabel('Frequency')
                axes[i].grid(True)
            
            plt.tight_layout()
            plt.show()
```

## 对比分析

### 模型对比
```python
class ComparisonAnalysis:
    """模型对比分析"""
    
    def compare_models(self, models: Dict[str, Any], 
                      env, num_episodes: int = 100) -> Dict:
        """多模型性能对比"""
        results = {}
        
        for name, model in models.items():
            evaluator = ModelEvaluator(model, env, {})
            performance = evaluator.evaluate_performance(num_episodes)
            results[name] = performance
        
        return results
    
    def plot_model_comparison(self, comparison_results: Dict):
        """模型对比可视化"""
        models = list(comparison_results.keys())
        metrics = ['mean_reward', 'std_reward', 'success_rate']
        
        fig, axes = plt.subplots(1, len(metrics), figsize=(5*len(metrics), 4))
        
        for i, metric in enumerate(metrics):
            values = [comparison_results[model][metric] for model in models]
            axes[i].bar(models, values)
            axes[i].set_title(f'{metric.replace("_", " ").title()}')
            axes[i].set_ylabel('Value')
            axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
```

## 评估配置

### 评估参数
```yaml
evaluation:
  # 基础参数
  num_episodes: 100            # 评估回合数
  deterministic: true          # 确定性策略评估
  render: false               # 是否渲染环境
  
  # 成功判定
  success_threshold: 5.0       # 成功奖励阈值
  
  # 统计参数
  confidence_interval: 0.95    # 置信区间
  bootstrap_samples: 1000     # 自助法采样数
  
  # 可视化
  save_plots: true            # 保存图表
  plot_format: "png"          # 图表格式
  dpi: 300                    # 图表分辨率
```

## 使用示例

### 基础评估
```python
from src.evaluation import ModelEvaluator
from src.models import ActorCritic
from src.environment import StudentEnvironment

# 加载模型和环境
model = ActorCritic.load('checkpoints/best_model.pth')
env = StudentEnvironment(config)

# 创建评估器
evaluator = ModelEvaluator(model, env, eval_config)

# 执行评估
results, report = evaluator.comprehensive_evaluation(num_episodes=100)

# 打印报告
print(report)
```

### 对比评估
```python
from src.evaluation import ComparisonAnalysis

# 加载多个模型
models = {
    'PPO': load_model('ppo_model.pth'),
    'A2C': load_model('a2c_model.pth'),
    'SAC': load_model('sac_model.pth')
}

# 对比分析
comparison = ComparisonAnalysis()
results = comparison.compare_models(models, env, num_episodes=50)
comparison.plot_model_comparison(results)
```

## 评估报告

### 自动报告生成
```python
def generate_evaluation_report(self, results: Dict) -> str:
    """生成评估报告"""
    report = f"""
    # PPO模型评估报告
    
    ## 性能指标
    - 平均奖励: {results['performance']['mean_reward']:.2f} ± {results['performance']['std_reward']:.2f}
    - 成功率: {results['performance']['success_rate']:.1%}
    - 收敛速度: {results['stability']['convergence_episodes']} episodes
    
    ## 稳定性分析
    - 性能方差: {results['stability']['performance_variance']:.4f}
    - 策略一致性: {results['stability']['policy_consistency']:.3f}
    
    ## 效率指标
    - 训练时间效率: {results['efficiency']['time_efficiency']:.2f} reward/hour
    - 样本效率: {results['efficiency']['sample_efficiency']:.4f} reward/sample
    
    ## 建议
    {self._generate_recommendations(results)}
    """
    
    return report
```

## 作者信息
- **Author**: sunsky
- **评估框架**: 基于强化学习评估最佳实践
- **可视化设计**: 结合数据科学和机器学习可视化标准

## TODO
- [ ] 添加统计显著性检验
- [ ] 实现在线评估监控
- [ ] 优化大规模评估性能
- [ ] 添加更多领域特定指标