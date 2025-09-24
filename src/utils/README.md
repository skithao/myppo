# 工具模块 (utils/)

## 模块功能

提供项目中通用的辅助功能，包括配置文件解析、日志记录、数据处理工具和可视化工具等。

## 文件结构

```
utils/
├── __init__.py              # 模块初始化
├── config.py                # 配置文件处理
├── logger.py                # 日志记录工具
├── data_utils.py            # 数据处理工具
├── visualization.py         # 可视化工具
├── file_utils.py            # 文件操作工具
├── math_utils.py            # 数学计算工具
└── device_utils.py          # 设备管理工具
```

## 核心工具类

### 1. 配置管理 (config.py)
```python
class Config:
    """配置文件管理器"""
    
    def __init__(self, config_path: str):
        """
        支持YAML、JSON格式配置文件
        提供配置验证和默认值设置
        """
        
    def load_config(self, config_path: str) -> Dict:
        """加载配置文件"""
        
    def validate_config(self, config: Dict) -> bool:
        """验证配置文件完整性"""
        
    def merge_configs(self, base_config: Dict, 
                     override_config: Dict) -> Dict:
        """合并配置文件"""
        
    def save_config(self, config: Dict, save_path: str):
        """保存配置文件"""

# 使用示例
config = Config('configs/training/default.yaml')
training_config = config.get_config()
```

### 2. 日志记录 (logger.py)
```python
class Logger:
    """统一日志记录器"""
    
    def __init__(self, name: str, log_dir: str = "logs", 
                 level: str = "INFO"):
        """
        支持控制台和文件双重输出
        集成TensorBoard和WandB记录
        """
        
    def info(self, message: str, **kwargs):
        """信息日志"""
        
    def warning(self, message: str, **kwargs):
        """警告日志"""
        
    def error(self, message: str, **kwargs):
        """错误日志"""
        
    def metric(self, name: str, value: float, step: int):
        """指标记录 (同时记录到TensorBoard和WandB)"""
        
    def log_hyperparameters(self, hparams: Dict):
        """超参数记录"""

# 使用示例
logger = Logger("PPO_Training", log_dir="logs/training")
logger.info("开始训练", epoch=1, lr=3e-4)
logger.metric("episode_reward", 15.6, step=100)
```

### 3. 数据处理工具 (data_utils.py)
```python
class DataProcessor:
    """数据处理工具集"""
    
    @staticmethod
    def normalize_data(data: np.ndarray, method: str = "minmax") -> np.ndarray:
        """数据标准化"""
        
    @staticmethod
    def split_dataset(data: np.ndarray, ratios: List[float] = [0.8, 0.1, 0.1]):
        """数据集划分"""
        
    @staticmethod
    def handle_missing_values(df: pd.DataFrame, 
                            strategy: str = "mean") -> pd.DataFrame:
        """缺失值处理"""
        
    @staticmethod
    def detect_outliers(data: np.ndarray, method: str = "iqr") -> np.ndarray:
        """异常值检测"""
        
    @staticmethod
    def balance_dataset(X: np.ndarray, y: np.ndarray, 
                       method: str = "smote") -> Tuple[np.ndarray, np.ndarray]:
        """数据平衡处理"""

# 使用示例
processor = DataProcessor()
normalized_data = processor.normalize_data(raw_data, method="standard")
train_data, val_data, test_data = processor.split_dataset(normalized_data)
```

### 4. 可视化工具 (visualization.py)
```python
class Visualizer:
    """可视化工具集"""
    
    def __init__(self, style: str = "seaborn", figsize: Tuple = (10, 6)):
        """初始化可视化配置"""
        
    def plot_training_curves(self, metrics: Dict[str, List[float]], 
                           save_path: str = None):
        """训练曲线可视化"""
        
    def plot_correlation_matrix(self, data: pd.DataFrame, 
                              save_path: str = None):
        """相关性矩阵热力图"""
        
    def plot_distribution(self, data: np.ndarray, title: str = "Distribution"):
        """数据分布可视化"""
        
    def plot_time_series(self, data: np.ndarray, timestamps: List = None):
        """时间序列可视化"""
        
    def create_dashboard(self, metrics: Dict, save_path: str = None):
        """创建监控仪表板"""

# 使用示例
viz = Visualizer(style="seaborn")
viz.plot_training_curves({"reward": rewards, "loss": losses})
viz.create_dashboard(training_metrics, "dashboard.html")
```

## 专用工具函数

### 数学工具 (math_utils.py)
```python
def moving_average(data: List[float], window_size: int) -> List[float]:
    """滑动平均计算"""
    
def exponential_moving_average(data: List[float], alpha: float) -> List[float]:
    """指数移动平均"""
    
def calculate_gae(rewards: List[float], values: List[float], 
                 gamma: float = 0.99, lambda_: float = 0.95) -> List[float]:
    """GAE优势估计计算"""
    
def discount_rewards(rewards: List[float], gamma: float = 0.99) -> List[float]:
    """折扣奖励计算"""
    
def normalize_advantages(advantages: List[float]) -> List[float]:
    """优势标准化"""
    
def compute_returns(rewards: List[float], values: List[float], 
                   gamma: float = 0.99) -> List[float]:
    """回报计算"""
```

### 设备管理 (device_utils.py)
```python
class DeviceManager:
    """设备管理器"""
    
    @staticmethod
    def get_device(prefer_gpu: bool = True) -> torch.device:
        """获取最佳计算设备"""
        
    @staticmethod
    def get_memory_info() -> Dict[str, float]:
        """获取内存使用信息"""
        
    @staticmethod
    def clear_cache():
        """清理GPU缓存"""
        
    @staticmethod
    def set_seed(seed: int = 42):
        """设置随机种子"""
        
    @staticmethod
    def optimize_for_inference(model: torch.nn.Module) -> torch.nn.Module:
        """推理优化"""

# 使用示例
device = DeviceManager.get_device()
DeviceManager.set_seed(42)
model = model.to(device)
```

### 文件操作 (file_utils.py)
```python
class FileManager:
    """文件管理器"""
    
    @staticmethod
    def ensure_dir(dir_path: str):
        """确保目录存在"""
        
    @staticmethod
    def save_json(data: Dict, file_path: str):
        """保存JSON文件"""
        
    @staticmethod
    def load_json(file_path: str) -> Dict:
        """加载JSON文件"""
        
    @staticmethod
    def save_pickle(obj: Any, file_path: str):
        """保存Pickle文件"""
        
    @staticmethod
    def load_pickle(file_path: str) -> Any:
        """加载Pickle文件"""
        
    @staticmethod
    def get_file_size(file_path: str) -> str:
        """获取文件大小"""
        
    @staticmethod
    def backup_file(file_path: str, backup_dir: str = "backups"):
        """文件备份"""

# 使用示例
FileManager.ensure_dir("logs/experiments")
FileManager.save_json(config, "configs/experiment_config.json")
```

## 实用装饰器

### 性能监控装饰器
```python
def timer(func):
    """函数执行时间监控"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"{func.__name__} 执行时间: {end_time - start_time:.4f}秒")
        return result
    return wrapper

def memory_monitor(func):
    """内存使用监控"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        import psutil
        process = psutil.Process()
        mem_before = process.memory_info().rss / 1024 / 1024  # MB
        result = func(*args, **kwargs)
        mem_after = process.memory_info().rss / 1024 / 1024   # MB
        print(f"{func.__name__} 内存使用: {mem_after - mem_before:.2f}MB")
        return result
    return wrapper

# 使用示例
@timer
@memory_monitor
def train_model():
    # 训练逻辑
    pass
```

### 异常处理装饰器
```python
def retry(max_attempts: int = 3, delay: float = 1.0):
    """重试装饰器"""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_attempts - 1:
                        raise e
                    time.sleep(delay)
            return None
        return wrapper
    return decorator

def safe_execute(default_return=None, log_error=True):
    """安全执行装饰器"""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if log_error:
                    logger.error(f"函数 {func.__name__} 执行失败: {str(e)}")
                return default_return
        return wrapper
    return decorator
```

## 配置模板

### 日志配置
```yaml
logging:
  level: "INFO"                # DEBUG, INFO, WARNING, ERROR
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  
  # 文件输出
  file_handler:
    enabled: true
    filename: "logs/training.log"
    max_bytes: 10485760         # 10MB
    backup_count: 5
  
  # 控制台输出
  console_handler:
    enabled: true
    level: "INFO"
  
  # TensorBoard
  tensorboard:
    enabled: true
    log_dir: "logs/tensorboard"
  
  # WandB
  wandb:
    enabled: true
    project: "ppo_student_optimization"
    entity: "sunsky"
```

### 可视化配置
```yaml
visualization:
  style: "seaborn"             # matplotlib, seaborn, ggplot
  figsize: [10, 6]
  dpi: 300
  
  # 颜色配置
  colors:
    primary: "#1f77b4"
    secondary: "#ff7f0e"
    success: "#2ca02c"
    warning: "#d62728"
  
  # 保存配置
  save_format: "png"           # png, pdf, svg
  save_dpi: 300
  bbox_inches: "tight"
```

## 使用示例

### 完整工具链使用
```python
from src.utils import Config, Logger, DataProcessor, Visualizer, DeviceManager

# 1. 配置管理
config = Config("configs/training/default.yaml")
training_config = config.get_config()

# 2. 日志记录
logger = Logger("PPO_Training", log_dir="logs")
logger.info("开始训练准备")

# 3. 设备管理
device = DeviceManager.get_device()
DeviceManager.set_seed(training_config['seed'])

# 4. 数据处理
processor = DataProcessor()
train_data = processor.normalize_data(raw_data)

# 5. 可视化
viz = Visualizer()
viz.plot_distribution(train_data, "训练数据分布")

logger.info("工具初始化完成", device=str(device))
```

## 性能优化

### 缓存机制
```python
from functools import lru_cache

@lru_cache(maxsize=128)
def expensive_computation(x: float) -> float:
    """昂贵计算的缓存版本"""
    return complex_calculation(x)
```

### 并行处理
```python
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

def parallel_process(data_list: List, func: Callable, 
                    max_workers: int = None) -> List:
    """并行处理数据"""
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(func, data_list))
    return results
```

## 作者信息
- **Author**: sunsky
- **工具设计**: 基于深度学习项目最佳实践
- **代码规范**: 遵循Python PEP8和类型注解标准

## TODO
- [ ] 添加分布式训练工具
- [ ] 实现自动超参数调优
- [ ] 优化大数据处理性能
- [ ] 添加模型解释性工具