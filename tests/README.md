# 测试目录 (tests/)

## 目录功能

包含项目的所有测试代码，确保代码质量和功能正确性，支持单元测试、集成测试和端到端测试。

## 目录结构

```
tests/
├── unit/                       # 单元测试
│   ├── test_data_fusion.py     # 数据融合测试
│   ├── test_environment.py     # 环境测试
│   ├── test_models.py          # 模型测试
│   ├── test_training.py        # 训练测试
│   ├── test_evaluation.py      # 评估测试
│   └── test_utils.py           # 工具函数测试
├── integration/                # 集成测试
│   ├── test_data_pipeline.py   # 数据管道测试
│   ├── test_training_pipeline.py  # 训练管道测试
│   ├── test_evaluation_pipeline.py # 评估管道测试
│   └── test_end_to_end.py      # 端到端测试
├── fixtures/                   # 测试数据和固定装置
│   ├── sample_data/            # 样本数据
│   │   ├── student_info.csv    # 学生信息样本
│   │   ├── course_grades.csv   # 课程成绩样本
│   │   └── attendance.csv      # 出勤记录样本
│   ├── models/                 # 测试模型
│   │   ├── test_actor.pth      # 测试Actor模型
│   │   └── test_critic.pth     # 测试Critic模型
│   └── configs/                # 测试配置
│       ├── test_config.yaml    # 测试配置文件
│       └── minimal_config.yaml # 最小配置文件
├── performance/                # 性能测试
│   ├── test_training_speed.py  # 训练速度测试
│   ├── test_memory_usage.py    # 内存使用测试
│   ├── test_inference_speed.py # 推理速度测试
│   └── benchmark_results.json  # 基准测试结果
├── conftest.py                 # pytest配置
├── requirements_test.txt       # 测试依赖
└── run_tests.py               # 测试运行脚本
```

## 测试框架和工具

### 1. 核心测试框架
```python
# requirements_test.txt
pytest>=7.0.0
pytest-cov>=4.0.0
pytest-mock>=3.10.0
pytest-xdist>=3.0.0
pytest-benchmark>=4.0.0
hypothesis>=6.0.0
factory-boy>=3.2.0
```

### 2. 测试配置 (conftest.py)
```python
"""
pytest配置文件
Author: sunsky
"""

import pytest
import torch
import numpy as np
import pandas as pd
import tempfile
import shutil
from pathlib import Path
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

@pytest.fixture(scope="session")
def test_config():
    """测试配置"""
    return {
        'device': 'cpu',  # 测试时使用CPU
        'batch_size': 4,
        'max_episodes': 10,
        'state_dim': 42,
        'action_dim': 6,
        'hidden_dim': 64,  # 减小隐藏层维度以加速测试
        'learning_rate': 1e-3,
        'random_seed': 42
    }

@pytest.fixture(scope="session")
def sample_data():
    """样本数据"""
    np.random.seed(42)
    
    n_students = 100
    
    # 学生基本信息
    student_info = pd.DataFrame({
        'student_id': range(1, n_students + 1),
        'age': np.random.randint(18, 25, n_students),
        'gender': np.random.choice(['M', 'F'], n_students),
        'major': np.random.choice(['CS', 'Math', 'Physics', 'Biology'], n_students),
        'year': np.random.choice([1, 2, 3, 4], n_students)
    })
    
    # 课程成绩
    course_grades = pd.DataFrame({
        'student_id': np.repeat(range(1, n_students + 1), 5),
        'course_id': np.tile(['C001', 'C002', 'C003', 'C004', 'C005'], n_students),
        'grade': np.random.normal(75, 15, n_students * 5).clip(0, 100),
        'semester': np.random.choice(['2024-1', '2024-2'], n_students * 5)
    })
    
    # 出勤记录
    attendance = pd.DataFrame({
        'student_id': np.repeat(range(1, n_students + 1), 20),
        'date': pd.date_range('2024-01-01', periods=20).tolist() * n_students,
        'status': np.random.choice(['present', 'absent', 'late'], n_students * 20, p=[0.8, 0.15, 0.05])
    })
    
    return {
        'student_info': student_info,
        'course_grades': course_grades,
        'attendance': attendance
    }

@pytest.fixture
def temp_dir():
    """临时目录"""
    temp_path = tempfile.mkdtemp()
    yield temp_path
    shutil.rmtree(temp_path)

@pytest.fixture
def mock_model(test_config):
    """模拟模型"""
    from src.models.networks.actor_critic import ActorCriticNetwork
    
    model = ActorCriticNetwork(
        state_dim=test_config['state_dim'],
        action_dim=test_config['action_dim'],
        hidden_dim=test_config['hidden_dim']
    )
    
    return model

@pytest.fixture
def mock_environment(test_config):
    """模拟环境"""
    from src.environment.student_env import StudentEnvironment
    
    env = StudentEnvironment(
        state_dim=test_config['state_dim'],
        action_dim=test_config['action_dim']
    )
    
    return env

@pytest.fixture(autouse=True)
def set_random_seeds(test_config):
    """设置随机种子"""
    seed = test_config['random_seed']
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

@pytest.fixture
def sample_batch(test_config):
    """样本批次数据"""
    batch_size = test_config['batch_size']
    state_dim = test_config['state_dim']
    action_dim = test_config['action_dim']
    
    return {
        'states': torch.randn(batch_size, state_dim),
        'actions': torch.randint(0, action_dim, (batch_size,)),
        'rewards': torch.randn(batch_size),
        'next_states': torch.randn(batch_size, state_dim),
        'dones': torch.randint(0, 2, (batch_size,)).bool()
    }

# 测试标记
def pytest_configure(config):
    """配置pytest标记"""
    config.addinivalue_line("markers", "slow: marks tests as slow")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")
    config.addinivalue_line("markers", "unit: marks tests as unit tests")
    config.addinivalue_line("markers", "performance: marks tests as performance tests")

# 测试收集钩子
def pytest_collection_modifyitems(config, items):
    """修改测试收集"""
    for item in items:
        # 为单元测试添加标记
        if "unit" in str(item.fspath):
            item.add_marker(pytest.mark.unit)
        # 为集成测试添加标记
        elif "integration" in str(item.fspath):
            item.add_marker(pytest.mark.integration)
        # 为性能测试添加标记
        elif "performance" in str(item.fspath):
            item.add_marker(pytest.mark.performance)
```

## 单元测试

### 1. 数据融合测试 (test_data_fusion.py)
```python
"""
数据融合模块单元测试
Author: sunsky
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch
import tempfile
import os

from src.data_fusion.data_loader import DataLoader
from src.data_fusion.preprocessor import DataPreprocessor
from src.data_fusion.feature_engineer import FeatureEngineer
from src.data_fusion.data_fusion import DataFusion

class TestDataLoader:
    """数据加载器测试"""
    
    def test_load_student_info(self, sample_data, temp_dir):
        """测试学生信息加载"""
        # 保存样本数据
        data_path = os.path.join(temp_dir, 'student_info.csv')
        sample_data['student_info'].to_csv(data_path, index=False)
        
        # 测试加载
        loader = DataLoader(temp_dir)
        loaded_data = loader.load_student_info()
        
        assert isinstance(loaded_data, pd.DataFrame)
        assert len(loaded_data) == 100
        assert 'student_id' in loaded_data.columns
        assert loaded_data['student_id'].nunique() == 100
    
    def test_load_course_grades(self, sample_data, temp_dir):
        """测试课程成绩加载"""
        data_path = os.path.join(temp_dir, 'course_grades.csv')
        sample_data['course_grades'].to_csv(data_path, index=False)
        
        loader = DataLoader(temp_dir)
        loaded_data = loader.load_course_grades()
        
        assert isinstance(loaded_data, pd.DataFrame)
        assert len(loaded_data) == 500  # 100 students * 5 courses
        assert 'grade' in loaded_data.columns
        assert loaded_data['grade'].between(0, 100).all()
    
    def test_load_nonexistent_file(self, temp_dir):
        """测试加载不存在的文件"""
        loader = DataLoader(temp_dir)
        
        with pytest.raises(FileNotFoundError):
            loader.load_student_info()
    
    def test_load_invalid_format(self, temp_dir):
        """测试加载无效格式文件"""
        # 创建无效CSV文件
        invalid_path = os.path.join(temp_dir, 'student_info.csv')
        with open(invalid_path, 'w') as f:
            f.write("invalid,csv,format\n1,2")  # 缺少列
        
        loader = DataLoader(temp_dir)
        
        with pytest.raises(pd.errors.ParserError):
            loader.load_student_info()

class TestDataPreprocessor:
    """数据预处理器测试"""
    
    def test_handle_missing_values(self, sample_data):
        """测试缺失值处理"""
        # 添加缺失值
        data = sample_data['course_grades'].copy()
        data.loc[0:10, 'grade'] = np.nan
        
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.handle_missing_values(data, strategy='mean')
        
        assert processed_data['grade'].isnull().sum() == 0
        assert processed_data['grade'].notna().all()
    
    def test_remove_outliers(self, sample_data):
        """测试异常值移除"""
        data = sample_data['course_grades'].copy()
        
        # 添加异常值
        data.loc[0, 'grade'] = 200  # 超出正常范围
        data.loc[1, 'grade'] = -50  # 负值
        
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.remove_outliers(data, column='grade', method='iqr')
        
        assert processed_data['grade'].max() <= 100
        assert processed_data['grade'].min() >= 0
        assert len(processed_data) < len(data)  # 异常值被移除
    
    def test_normalize_features(self, sample_data):
        """测试特征标准化"""
        data = sample_data['course_grades'].copy()
        
        preprocessor = DataPreprocessor()
        normalized_data = preprocessor.normalize_features(data, columns=['grade'])
        
        # 检查标准化后的统计特性
        assert abs(normalized_data['grade'].mean()) < 1e-10  # 均值接近0
        assert abs(normalized_data['grade'].std() - 1) < 1e-10  # 标准差接近1
    
    def test_encode_categorical(self, sample_data):
        """测试分类变量编码"""
        data = sample_data['student_info'].copy()
        
        preprocessor = DataPreprocessor()
        encoded_data = preprocessor.encode_categorical(data, columns=['gender', 'major'])
        
        # 检查编码结果
        assert 'gender_M' in encoded_data.columns
        assert 'gender_F' in encoded_data.columns
        assert 'major_CS' in encoded_data.columns
        assert encoded_data[['gender_M', 'gender_F']].sum(axis=1).eq(1).all()

class TestFeatureEngineer:
    """特征工程测试"""
    
    def test_create_statistical_features(self, sample_data):
        """测试统计特征创建"""
        data = sample_data['course_grades'].copy()
        
        engineer = FeatureEngineer()
        features = engineer.create_statistical_features(data, group_by='student_id', target='grade')
        
        assert 'grade_mean' in features.columns
        assert 'grade_std' in features.columns
        assert 'grade_min' in features.columns
        assert 'grade_max' in features.columns
        assert len(features) == data['student_id'].nunique()
    
    def test_create_time_features(self, sample_data):
        """测试时间特征创建"""
        data = sample_data['attendance'].copy()
        
        engineer = FeatureEngineer()
        features = engineer.create_time_features(data, date_column='date')
        
        assert 'year' in features.columns
        assert 'month' in features.columns
        assert 'day_of_week' in features.columns
        assert 'is_weekend' in features.columns
    
    def test_create_interaction_features(self, sample_data):
        """测试交互特征创建"""
        data = sample_data['student_info'].copy()
        data['gpa'] = np.random.uniform(2.0, 4.0, len(data))
        
        engineer = FeatureEngineer()
        features = engineer.create_interaction_features(
            data, 
            feature_pairs=[('age', 'gpa'), ('year', 'gpa')]
        )
        
        assert 'age_x_gpa' in features.columns
        assert 'year_x_gpa' in features.columns
        assert len(features) == len(data)

class TestDataFusion:
    """数据融合测试"""
    
    def test_fuse_all_datasets(self, sample_data, temp_dir):
        """测试完整数据融合"""
        # 保存所有样本数据
        for name, data in sample_data.items():
            data.to_csv(os.path.join(temp_dir, f'{name}.csv'), index=False)
        
        fusion = DataFusion(temp_dir)
        fused_data = fusion.fuse_all_datasets()
        
        assert isinstance(fused_data, pd.DataFrame)
        assert len(fused_data) == 100  # 应该有100个学生
        assert 'student_id' in fused_data.columns
        
        # 检查融合后的特征数量
        expected_features = [
            'age', 'gender_encoded', 'major_encoded',  # 学生信息
            'avg_grade', 'grade_std',  # 成绩统计
            'attendance_rate'  # 出勤率
        ]
        
        for feature in expected_features:
            assert any(feature in col for col in fused_data.columns)
    
    def test_validate_fused_data(self, sample_data, temp_dir):
        """测试融合数据验证"""
        # 保存样本数据
        for name, data in sample_data.items():
            data.to_csv(os.path.join(temp_dir, f'{name}.csv'), index=False)
        
        fusion = DataFusion(temp_dir)
        fused_data = fusion.fuse_all_datasets()
        
        # 验证数据质量
        validation_result = fusion.validate_fused_data(fused_data)
        
        assert validation_result['is_valid']
        assert validation_result['missing_ratio'] < 0.1  # 缺失值比例小于10%
        assert validation_result['duplicate_ratio'] == 0  # 无重复记录
        assert validation_result['feature_count'] > 10  # 特征数量合理
    
    @pytest.mark.parametrize("missing_ratio", [0.1, 0.3, 0.5])
    def test_handle_different_missing_ratios(self, sample_data, temp_dir, missing_ratio):
        """测试不同缺失值比例的处理"""
        # 人为添加缺失值
        data = sample_data['course_grades'].copy()
        n_missing = int(len(data) * missing_ratio)
        missing_indices = np.random.choice(len(data), n_missing, replace=False)
        data.loc[missing_indices, 'grade'] = np.nan
        
        data.to_csv(os.path.join(temp_dir, 'course_grades.csv'), index=False)
        
        # 保存其他数据
        for name, df in sample_data.items():
            if name != 'course_grades':
                df.to_csv(os.path.join(temp_dir, f'{name}.csv'), index=False)
        
        fusion = DataFusion(temp_dir)
        
        if missing_ratio > 0.4:  # 缺失值过多时应该抛出警告
            with pytest.warns(UserWarning):
                fused_data = fusion.fuse_all_datasets()
        else:
            fused_data = fusion.fuse_all_datasets()
        
        # 验证处理结果
        assert isinstance(fused_data, pd.DataFrame)
        assert len(fused_data) > 0
```

### 2. 模型测试 (test_models.py)
```python
"""
模型模块单元测试
Author: sunsky
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from unittest.mock import Mock, patch

from src.models.networks.actor_critic import ActorCriticNetwork
from src.models.networks.feature_extractor import FeatureExtractor
from src.models.components.attention import MultiHeadAttention
from src.models.components.normalization import LayerNorm

class TestActorCriticNetwork:
    """Actor-Critic网络测试"""
    
    def test_network_initialization(self, test_config):
        """测试网络初始化"""
        model = ActorCriticNetwork(
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim'],
            hidden_dim=test_config['hidden_dim']
        )
        
        assert isinstance(model, nn.Module)
        assert hasattr(model, 'actor')
        assert hasattr(model, 'critic')
        assert hasattr(model, 'feature_extractor')
    
    def test_forward_pass(self, mock_model, test_config):
        """测试前向传播"""
        batch_size = test_config['batch_size']
        state_dim = test_config['state_dim']
        
        # 创建输入
        states = torch.randn(batch_size, state_dim)
        
        # 前向传播
        actor_output, critic_output = mock_model(states)
        
        # 检查输出形状
        assert actor_output.shape == (batch_size, test_config['action_dim'])
        assert critic_output.shape == (batch_size, 1)
        
        # 检查输出范围
        assert torch.all(actor_output >= 0)  # 概率应该非负
        assert torch.allclose(actor_output.sum(dim=1), torch.ones(batch_size), atol=1e-6)  # 概率和为1
    
    def test_parameter_count(self, mock_model):
        """测试参数数量"""
        total_params = sum(p.numel() for p in mock_model.parameters())
        trainable_params = sum(p.numel() for p in mock_model.parameters() if p.requires_grad)
        
        assert total_params > 0
        assert trainable_params == total_params  # 所有参数都应该可训练
        assert total_params < 1e6  # 参数数量应该合理（小于100万）
    
    def test_gradient_flow(self, mock_model, test_config):
        """测试梯度流"""
        batch_size = test_config['batch_size']
        state_dim = test_config['state_dim']
        
        states = torch.randn(batch_size, state_dim, requires_grad=True)
        actor_output, critic_output = mock_model(states)
        
        # 计算损失
        actor_loss = -actor_output.mean()
        critic_loss = critic_output.pow(2).mean()
        total_loss = actor_loss + critic_loss
        
        # 反向传播
        total_loss.backward()
        
        # 检查梯度
        for name, param in mock_model.named_parameters():
            assert param.grad is not None, f"参数 {name} 没有梯度"
            assert not torch.isnan(param.grad).any(), f"参数 {name} 的梯度包含NaN"
            assert not torch.isinf(param.grad).any(), f"参数 {name} 的梯度包含Inf"
    
    def test_model_modes(self, mock_model, test_config):
        """测试模型模式切换"""
        batch_size = test_config['batch_size']
        state_dim = test_config['state_dim']
        states = torch.randn(batch_size, state_dim)
        
        # 训练模式
        mock_model.train()
        assert mock_model.training
        
        train_actor, train_critic = mock_model(states)
        
        # 评估模式
        mock_model.eval()
        assert not mock_model.training
        
        with torch.no_grad():
            eval_actor, eval_critic = mock_model(states)
        
        # 在确定性层（如Linear）中，输出应该相同
        # 但如果有Dropout等随机层，输出可能不同
        assert train_actor.shape == eval_actor.shape
        assert train_critic.shape == eval_critic.shape

class TestFeatureExtractor:
    """特征提取器测试"""
    
    def test_feature_extraction(self, test_config):
        """测试特征提取"""
        extractor = FeatureExtractor(
            input_dim=test_config['state_dim'],
            hidden_dim=test_config['hidden_dim']
        )
        
        batch_size = test_config['batch_size']
        inputs = torch.randn(batch_size, test_config['state_dim'])
        
        features = extractor(inputs)
        
        assert features.shape == (batch_size, test_config['hidden_dim'])
        assert not torch.isnan(features).any()
        assert not torch.isinf(features).any()
    
    def test_feature_normalization(self, test_config):
        """测试特征标准化"""
        extractor = FeatureExtractor(
            input_dim=test_config['state_dim'],
            hidden_dim=test_config['hidden_dim'],
            use_layer_norm=True
        )
        
        batch_size = test_config['batch_size']
        inputs = torch.randn(batch_size, test_config['state_dim']) * 100  # 大数值输入
        
        features = extractor(inputs)
        
        # 检查特征是否被适当标准化
        assert features.abs().max() < 10  # 输出应该在合理范围内
        assert features.std() > 0.1  # 应该有足够的方差

class TestAttentionMechanism:
    """注意力机制测试"""
    
    def test_multihead_attention(self, test_config):
        """测试多头注意力"""
        d_model = test_config['hidden_dim']
        n_heads = 4
        
        attention = MultiHeadAttention(d_model, n_heads)
        
        batch_size = test_config['batch_size']
        seq_len = 10
        
        # 创建输入
        query = torch.randn(batch_size, seq_len, d_model)
        key = torch.randn(batch_size, seq_len, d_model)
        value = torch.randn(batch_size, seq_len, d_model)
        
        # 前向传播
        output, attention_weights = attention(query, key, value)
        
        # 检查输出形状
        assert output.shape == (batch_size, seq_len, d_model)
        assert attention_weights.shape == (batch_size, n_heads, seq_len, seq_len)
        
        # 检查注意力权重
        assert torch.allclose(attention_weights.sum(dim=-1), torch.ones_like(attention_weights.sum(dim=-1)), atol=1e-6)
    
    def test_attention_mask(self, test_config):
        """测试注意力掩码"""
        d_model = test_config['hidden_dim']
        n_heads = 4
        
        attention = MultiHeadAttention(d_model, n_heads)
        
        batch_size = test_config['batch_size']
        seq_len = 10
        
        query = torch.randn(batch_size, seq_len, d_model)
        key = torch.randn(batch_size, seq_len, d_model)
        value = torch.randn(batch_size, seq_len, d_model)
        
        # 创建掩码（掩盖后半部分）
        mask = torch.zeros(batch_size, seq_len, seq_len)
        mask[:, :, seq_len//2:] = float('-inf')
        
        output, attention_weights = attention(query, key, value, mask=mask)
        
        # 检查掩码效果
        masked_weights = attention_weights[:, :, :, seq_len//2:]
        assert torch.allclose(masked_weights, torch.zeros_like(masked_weights), atol=1e-6)

class TestModelSaving:
    """模型保存和加载测试"""
    
    def test_save_and_load_model(self, mock_model, temp_dir):
        """测试模型保存和加载"""
        import os
        
        # 保存模型
        model_path = os.path.join(temp_dir, 'test_model.pth')
        torch.save(mock_model.state_dict(), model_path)
        
        # 创建新模型实例
        new_model = ActorCriticNetwork(
            state_dim=42,
            action_dim=6,
            hidden_dim=64
        )
        
        # 加载权重
        new_model.load_state_dict(torch.load(model_path))
        
        # 比较参数
        for (name1, param1), (name2, param2) in zip(
            mock_model.named_parameters(), 
            new_model.named_parameters()
        ):
            assert name1 == name2
            assert torch.allclose(param1, param2)
    
    def test_model_checkpoint(self, mock_model, temp_dir):
        """测试模型检查点"""
        import os
        
        # 创建检查点
        checkpoint = {
            'model_state_dict': mock_model.state_dict(),
            'epoch': 100,
            'loss': 0.5,
            'optimizer_state_dict': {},  # 简化
            'config': {'state_dim': 42, 'action_dim': 6}
        }
        
        checkpoint_path = os.path.join(temp_dir, 'checkpoint.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # 加载检查点
        loaded_checkpoint = torch.load(checkpoint_path)
        
        assert 'model_state_dict' in loaded_checkpoint
        assert loaded_checkpoint['epoch'] == 100
        assert loaded_checkpoint['loss'] == 0.5
        assert loaded_checkpoint['config']['state_dim'] == 42

@pytest.mark.performance
class TestModelPerformance:
    """模型性能测试"""
    
    def test_inference_speed(self, mock_model, test_config):
        """测试推理速度"""
        import time
        
        batch_size = 32
        state_dim = test_config['state_dim']
        
        states = torch.randn(batch_size, state_dim)
        
        # 预热
        for _ in range(10):
            with torch.no_grad():
                mock_model(states)
        
        # 测试推理时间
        start_time = time.time()
        n_iterations = 100
        
        mock_model.eval()
        with torch.no_grad():
            for _ in range(n_iterations):
                actor_output, critic_output = mock_model(states)
        
        end_time = time.time()
        avg_time = (end_time - start_time) / n_iterations
        
        # 推理时间应该小于10ms
        assert avg_time < 0.01, f"推理时间过长: {avg_time:.4f}s"
    
    def test_memory_usage(self, test_config):
        """测试内存使用"""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # 创建大模型
        large_model = ActorCriticNetwork(
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim'],
            hidden_dim=512  # 更大的隐藏层
        )
        
        current_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = current_memory - initial_memory
        
        # 内存增长应该在合理范围内（小于100MB）
        assert memory_increase < 100, f"内存使用过多: {memory_increase:.2f}MB"
        
        # 清理
        del large_model
```

### 3. 训练测试 (test_training.py)
```python
"""
训练模块单元测试
Author: sunsky
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from src.training.ppo_trainer import PPOTrainer
from src.training.algorithms.ppo import PPOAlgorithm
from src.training.optimizers.adam_optimizer import AdamOptimizer

class TestPPOAlgorithm:
    """PPO算法测试"""
    
    def test_ppo_loss_calculation(self, mock_model, test_config):
        """测试PPO损失计算"""
        ppo = PPOAlgorithm(
            model=mock_model,
            lr=test_config['learning_rate'],
            clip_epsilon=0.2,
            value_coef=0.5,
            entropy_coef=0.01
        )
        
        batch_size = test_config['batch_size']
        state_dim = test_config['state_dim']
        action_dim = test_config['action_dim']
        
        # 创建批次数据
        batch = {
            'states': torch.randn(batch_size, state_dim),
            'actions': torch.randint(0, action_dim, (batch_size,)),
            'old_log_probs': torch.randn(batch_size),
            'advantages': torch.randn(batch_size),
            'returns': torch.randn(batch_size)
        }
        
        # 计算损失
        losses = ppo.compute_loss(batch)
        
        assert 'policy_loss' in losses
        assert 'value_loss' in losses
        assert 'entropy_loss' in losses
        assert 'total_loss' in losses
        
        # 检查损失值
        for loss_name, loss_value in losses.items():
            assert isinstance(loss_value, torch.Tensor)
            assert loss_value.dim() == 0  # 标量
            assert not torch.isnan(loss_value)
            assert not torch.isinf(loss_value)
    
    def test_ppo_clipping(self, mock_model, test_config):
        """测试PPO裁剪机制"""
        ppo = PPOAlgorithm(
            model=mock_model,
            lr=test_config['learning_rate'],
            clip_epsilon=0.2
        )
        
        batch_size = test_config['batch_size']
        
        # 创建测试数据
        old_log_probs = torch.randn(batch_size)
        new_log_probs = old_log_probs + torch.randn(batch_size) * 0.5  # 添加一些变化
        advantages = torch.randn(batch_size)
        
        # 计算比率
        ratio = torch.exp(new_log_probs - old_log_probs)
        
        # 计算裁剪损失
        clipped_loss = ppo._compute_policy_loss(ratio, advantages)
        
        assert isinstance(clipped_loss, torch.Tensor)
        assert clipped_loss.dim() == 0
        assert not torch.isnan(clipped_loss)
    
    def test_advantage_estimation(self, mock_model, test_config):
        """测试优势估计"""
        ppo = PPOAlgorithm(
            model=mock_model,
            lr=test_config['learning_rate'],
            gae_lambda=0.95,
            gamma=0.99
        )
        
        batch_size = test_config['batch_size']
        
        # 创建轨迹数据
        rewards = torch.randn(batch_size)
        values = torch.randn(batch_size)
        next_values = torch.randn(batch_size)
        dones = torch.randint(0, 2, (batch_size,)).bool()
        
        # 计算优势
        advantages = ppo.compute_gae(rewards, values, next_values, dones)
        
        assert advantages.shape == (batch_size,)
        assert not torch.isnan(advantages).any()
        assert not torch.isinf(advantages).any()

class TestPPOTrainer:
    """PPO训练器测试"""
    
    def test_trainer_initialization(self, mock_model, mock_environment, test_config):
        """测试训练器初始化"""
        trainer = PPOTrainer(
            model=mock_model,
            env=mock_environment,
            config=test_config
        )
        
        assert trainer.model is mock_model
        assert trainer.env is mock_environment
        assert hasattr(trainer, 'optimizer')
        assert hasattr(trainer, 'scheduler')
    
    def test_collect_trajectories(self, mock_model, mock_environment, test_config):
        """测试轨迹收集"""
        # 模拟环境行为
        mock_environment.reset.return_value = torch.randn(test_config['state_dim'])
        mock_environment.step.return_value = (
            torch.randn(test_config['state_dim']),  # next_state
            torch.randn(1),  # reward
            False,  # done
            {}  # info
        )
        
        trainer = PPOTrainer(
            model=mock_model,
            env=mock_environment,
            config=test_config
        )
        
        # 收集轨迹
        trajectories = trainer.collect_trajectories(n_steps=10)
        
        assert 'states' in trajectories
        assert 'actions' in trajectories
        assert 'rewards' in trajectories
        assert 'log_probs' in trajectories
        assert 'values' in trajectories
        
        # 检查轨迹长度
        for key, value in trajectories.items():
            assert len(value) == 10
    
    def test_training_step(self, mock_model, mock_environment, test_config):
        """测试训练步骤"""
        trainer = PPOTrainer(
            model=mock_model,
            env=mock_environment,
            config=test_config
        )
        
        # 创建模拟轨迹
        trajectories = {
            'states': torch.randn(10, test_config['state_dim']),
            'actions': torch.randint(0, test_config['action_dim'], (10,)),
            'rewards': torch.randn(10),
            'log_probs': torch.randn(10),
            'values': torch.randn(10),
            'dones': torch.randint(0, 2, (10,)).bool()
        }
        
        # 执行训练步骤
        with patch.object(trainer, 'collect_trajectories', return_value=trajectories):
            losses = trainer.training_step()
        
        assert isinstance(losses, dict)
        assert 'policy_loss' in losses
        assert 'value_loss' in losses
        assert 'total_loss' in losses
    
    def test_evaluation(self, mock_model, mock_environment, test_config):
        """测试模型评估"""
        # 模拟环境行为
        mock_environment.reset.return_value = torch.randn(test_config['state_dim'])
        mock_environment.step.return_value = (
            torch.randn(test_config['state_dim']),
            torch.randn(1),
            True,  # episode done
            {}
        )
        
        trainer = PPOTrainer(
            model=mock_model,
            env=mock_environment,
            config=test_config
        )
        
        # 执行评估
        eval_results = trainer.evaluate(n_episodes=5)
        
        assert 'mean_reward' in eval_results
        assert 'std_reward' in eval_results
        assert 'mean_episode_length' in eval_results
        assert isinstance(eval_results['mean_reward'], float)
    
    @pytest.mark.slow
    def test_full_training_loop(self, mock_model, mock_environment, test_config):
        """测试完整训练循环"""
        # 简化配置以加速测试
        test_config['max_episodes'] = 5
        
        trainer = PPOTrainer(
            model=mock_model,
            env=mock_environment,
            config=test_config
        )
        
        # 模拟环境行为
        mock_environment.reset.return_value = torch.randn(test_config['state_dim'])
        mock_environment.step.return_value = (
            torch.randn(test_config['state_dim']),
            torch.randn(1),
            False,
            {}
        )
        
        # 执行训练
        training_history = trainer.train()
        
        assert isinstance(training_history, dict)
        assert 'episode_rewards' in training_history
        assert 'losses' in training_history
        assert len(training_history['episode_rewards']) <= test_config['max_episodes']

class TestOptimizer:
    """优化器测试"""
    
    def test_adam_optimizer(self, mock_model, test_config):
        """测试Adam优化器"""
        optimizer = AdamOptimizer(
            model.parameters(),
            lr=test_config['learning_rate'],
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # 创建损失
        dummy_input = torch.randn(1, test_config['state_dim'])
        actor_output, critic_output = mock_model(dummy_input)
        loss = actor_output.sum() + critic_output.sum()
        
        # 记录初始参数
        initial_params = [param.clone() for param in mock_model.parameters()]
        
        # 优化步骤
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 检查参数是否更新
        for initial_param, current_param in zip(initial_params, mock_model.parameters()):
            assert not torch.allclose(initial_param, current_param), "参数没有更新"
    
    def test_learning_rate_scheduling(self, mock_model, test_config):
        """测试学习率调度"""
        from torch.optim.lr_scheduler import StepLR
        
        optimizer = torch.optim.Adam(mock_model.parameters(), lr=test_config['learning_rate'])
        scheduler = StepLR(optimizer, step_size=10, gamma=0.9)
        
        initial_lr = optimizer.param_groups[0]['lr']
        
        # 执行多个调度步骤
        for _ in range(15):
            scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        # 学习率应该降低
        assert current_lr < initial_lr
        assert abs(current_lr - initial_lr * (0.9 ** 1)) < 1e-6  # 经过一次衰减
    
    def test_gradient_clipping(self, mock_model, test_config):
        """测试梯度裁剪"""
        from torch.nn.utils import clip_grad_norm_
        
        optimizer = torch.optim.Adam(mock_model.parameters(), lr=test_config['learning_rate'])
        
        # 创建大梯度
        dummy_input = torch.randn(1, test_config['state_dim'])
        actor_output, critic_output = mock_model(dummy_input)
        loss = (actor_output.sum() + critic_output.sum()) * 1000  # 放大损失
        
        optimizer.zero_grad()
        loss.backward()
        
        # 裁剪前的梯度范数
        grad_norm_before = torch.nn.utils.clip_grad_norm_(mock_model.parameters(), float('inf'))
        
        # 重新计算梯度（因为clip_grad_norm_会修改梯度）
        optimizer.zero_grad()
        loss.backward()
        
        # 裁剪梯度
        max_grad_norm = 1.0
        grad_norm_after = clip_grad_norm_(mock_model.parameters(), max_grad_norm)
        
        # 检查裁剪效果
        if grad_norm_before > max_grad_norm:
            assert grad_norm_after <= max_grad_norm + 1e-6
```

## 集成测试

### 1. 端到端测试 (test_end_to_end.py)
```python
"""
端到端集成测试
Author: sunsky
"""

import pytest
import torch
import pandas as pd
import numpy as np
import tempfile
import os
import shutil
from unittest.mock import patch

from src.data_fusion.data_fusion import DataFusion
from src.environment.student_env import StudentEnvironment
from src.models.networks.actor_critic import ActorCriticNetwork
from src.training.ppo_trainer import PPOTrainer
from src.evaluation.evaluator import Evaluator

@pytest.mark.integration
class TestEndToEndPipeline:
    """端到端管道测试"""
    
    def test_complete_pipeline(self, sample_data, temp_dir, test_config):
        """测试完整的训练管道"""
        
        # 1. 数据准备
        for name, data in sample_data.items():
            data.to_csv(os.path.join(temp_dir, f'{name}.csv'), index=False)
        
        # 2. 数据融合
        fusion = DataFusion(temp_dir)
        fused_data = fusion.fuse_all_datasets()
        
        assert isinstance(fused_data, pd.DataFrame)
        assert len(fused_data) > 0
        
        # 3. 环境创建
        env = StudentEnvironment(
            data=fused_data,
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim']
        )
        
        # 4. 模型创建
        model = ActorCriticNetwork(
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim'],
            hidden_dim=test_config['hidden_dim']
        )
        
        # 5. 训练器创建
        trainer = PPOTrainer(
            model=model,
            env=env,
            config={**test_config, 'max_episodes': 5}  # 减少训练轮数
        )
        
        # 6. 执行训练
        training_history = trainer.train()
        
        assert isinstance(training_history, dict)
        assert 'episode_rewards' in training_history
        assert len(training_history['episode_rewards']) > 0
        
        # 7. 模型评估
        evaluator = Evaluator(model, env)
        eval_results = evaluator.evaluate(n_episodes=3)
        
        assert 'mean_reward' in eval_results
        assert isinstance(eval_results['mean_reward'], float)
        
        # 8. 模型保存
        model_path = os.path.join(temp_dir, 'trained_model.pth')
        torch.save(model.state_dict(), model_path)
        
        assert os.path.exists(model_path)
        
        # 9. 模型加载和验证
        new_model = ActorCriticNetwork(
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim'],
            hidden_dim=test_config['hidden_dim']
        )
        new_model.load_state_dict(torch.load(model_path))
        
        # 验证加载的模型
        test_state = torch.randn(1, test_config['state_dim'])
        
        model.eval()
        new_model.eval()
        
        with torch.no_grad():
            original_output = model(test_state)
            loaded_output = new_model(test_state)
        
        # 输出应该相同
        assert torch.allclose(original_output[0], loaded_output[0], atol=1e-6)
        assert torch.allclose(original_output[1], loaded_output[1], atol=1e-6)
    
    def test_data_pipeline_robustness(self, temp_dir, test_config):
        """测试数据管道鲁棒性"""
        
        # 创建有问题的数据
        problematic_data = {
            'student_info': pd.DataFrame({
                'student_id': [1, 2, 3, 4, 5],
                'age': [20, np.nan, 22, 19, 21],  # 包含缺失值
                'gender': ['M', 'F', 'M', 'Unknown', 'F'],  # 包含异常值
                'major': ['CS', 'Math', 'CS', 'Physics', 'CS']
            }),
            'course_grades': pd.DataFrame({
                'student_id': [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
                'course_id': ['C001', 'C002'] * 5,
                'grade': [85, 90, np.nan, 78, 92, 88, -10, 150, 75, 80],  # 包含异常值
                'semester': ['2024-1'] * 10
            }),
            'attendance': pd.DataFrame({
                'student_id': [1, 2, 3, 4, 5] * 4,
                'date': pd.date_range('2024-01-01', periods=4).tolist() * 5,
                'status': ['present', 'absent', 'late', 'present', 'absent'] * 4
            })
        }
        
        # 保存问题数据
        for name, data in problematic_data.items():
            data.to_csv(os.path.join(temp_dir, f'{name}.csv'), index=False)
        
        # 测试数据融合是否能处理问题数据
        fusion = DataFusion(temp_dir)
        
        # 应该能够处理问题数据而不崩溃
        try:
            fused_data = fusion.fuse_all_datasets()
            assert isinstance(fused_data, pd.DataFrame)
            assert len(fused_data) > 0
            
            # 检查数据质量
            validation_result = fusion.validate_fused_data(fused_data)
            
            # 即使原始数据有问题，融合后的数据应该是有效的
            assert validation_result['is_valid'] or validation_result['missing_ratio'] < 0.5
            
        except Exception as e:
            pytest.fail(f"数据融合应该能处理问题数据，但抛出了异常: {e}")
    
    def test_model_convergence(self, sample_data, temp_dir, test_config):
        """测试模型收敛性"""
        
        # 准备数据
        for name, data in sample_data.items():
            data.to_csv(os.path.join(temp_dir, f'{name}.csv'), index=False)
        
        fusion = DataFusion(temp_dir)
        fused_data = fusion.fuse_all_datasets()
        
        # 创建环境和模型
        env = StudentEnvironment(
            data=fused_data,
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim']
        )
        
        model = ActorCriticNetwork(
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim'],
            hidden_dim=test_config['hidden_dim']
        )
        
        # 训练配置
        training_config = {
            **test_config,
            'max_episodes': 20,  # 增加训练轮数以观察收敛
            'learning_rate': 1e-3
        }
        
        trainer = PPOTrainer(model, env, training_config)
        
        # 执行训练
        training_history = trainer.train()
        
        # 检查收敛性
        episode_rewards = training_history['episode_rewards']
        
        if len(episode_rewards) >= 10:
            # 计算前半部分和后半部分的平均奖励
            mid_point = len(episode_rewards) // 2
            early_rewards = np.mean(episode_rewards[:mid_point])
            late_rewards = np.mean(episode_rewards[mid_point:])
            
            # 后期奖励应该不低于前期（表明学习有效果）
            improvement = late_rewards - early_rewards
            
            # 允许一定的波动，但总体应该有改善趋势
            assert improvement >= -5.0, f"模型没有显示学习改善，改善值: {improvement}"
    
    def test_memory_efficiency(self, sample_data, temp_dir, test_config):
        """测试内存效率"""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # 准备数据
        for name, data in sample_data.items():
            data.to_csv(os.path.join(temp_dir, f'{name}.csv'), index=False)
        
        # 执行完整管道
        fusion = DataFusion(temp_dir)
        fused_data = fusion.fuse_all_datasets()
        
        env = StudentEnvironment(
            data=fused_data,
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim']
        )
        
        model = ActorCriticNetwork(
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim'],
            hidden_dim=test_config['hidden_dim']
        )
        
        trainer = PPOTrainer(model, env, {**test_config, 'max_episodes': 5})
        training_history = trainer.train()
        
        # 检查内存使用
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory
        
        # 内存增长应该在合理范围内（小于500MB）
        assert memory_increase < 500, f"内存使用过多: {memory_increase:.2f}MB"
    
    def test_reproducibility(self, sample_data, temp_dir, test_config):
        """测试结果可重现性"""
        
        # 准备数据
        for name, data in sample_data.items():
            data.to_csv(os.path.join(temp_dir, f'{name}.csv'), index=False)
        
        def run_training():
            """运行一次完整训练"""
            # 设置随机种子
            torch.manual_seed(test_config['random_seed'])
            np.random.seed(test_config['random_seed'])
            
            fusion = DataFusion(temp_dir)
            fused_data = fusion.fuse_all_datasets()
            
            env = StudentEnvironment(
                data=fused_data,
                state_dim=test_config['state_dim'],
                action_dim=test_config['action_dim']
            )
            
            model = ActorCriticNetwork(
                state_dim=test_config['state_dim'],
                action_dim=test_config['action_dim'],
                hidden_dim=test_config['hidden_dim']
            )
            
            trainer = PPOTrainer(model, env, {**test_config, 'max_episodes': 5})
            training_history = trainer.train()
            
            return training_history['episode_rewards']
        
        # 运行两次训练
        rewards_1 = run_training()
        rewards_2 = run_training()
        
        # 结果应该相同（或非常接近）
        assert len(rewards_1) == len(rewards_2)
        
        for r1, r2 in zip(rewards_1, rewards_2):
            assert abs(r1 - r2) < 1e-3, f"结果不可重现: {r1} vs {r2}"

@pytest.mark.integration
class TestErrorHandling:
    """错误处理测试"""
    
    def test_missing_data_files(self, temp_dir, test_config):
        """测试缺失数据文件的处理"""
        
        # 不创建任何数据文件
        fusion = DataFusion(temp_dir)
        
        with pytest.raises(FileNotFoundError):
            fusion.fuse_all_datasets()
    
    def test_corrupted_model_loading(self, temp_dir, test_config):
        """测试损坏模型加载的处理"""
        
        # 创建损坏的模型文件
        corrupted_model_path = os.path.join(temp_dir, 'corrupted_model.pth')
        with open(corrupted_model_path, 'w') as f:
            f.write("这不是一个有效的PyTorch模型文件")
        
        model = ActorCriticNetwork(
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim'],
            hidden_dim=test_config['hidden_dim']
        )
        
        with pytest.raises((RuntimeError, pickle.UnpicklingError)):
            model.load_state_dict(torch.load(corrupted_model_path))
    
    def test_invalid_environment_state(self, sample_data, temp_dir, test_config):
        """测试无效环境状态的处理"""
        
        # 准备数据
        for name, data in sample_data.items():
            data.to_csv(os.path.join(temp_dir, f'{name}.csv'), index=False)
        
        fusion = DataFusion(temp_dir)
        fused_data = fusion.fuse_all_datasets()
        
        env = StudentEnvironment(
            data=fused_data,
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim']
        )
        
        # 测试无效动作
        state = env.reset()
        
        with pytest.raises((ValueError, IndexError)):
            env.step(test_config['action_dim'] + 10)  # 超出动作空间的动作
    
    def test_training_interruption_recovery(self, sample_data, temp_dir, test_config):
        """测试训练中断恢复"""
        
        # 准备数据
        for name, data in sample_data.items():
            data.to_csv(os.path.join(temp_dir, f'{name}.csv'), index=False)
        
        fusion = DataFusion(temp_dir)
        fused_data = fusion.fuse_all_datasets()
        
        env = StudentEnvironment(
            data=fused_data,
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim']
        )
        
        model = ActorCriticNetwork(
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim'],
            hidden_dim=test_config['hidden_dim']
        )
        
        trainer = PPOTrainer(model, env, {**test_config, 'max_episodes': 10})
        
        # 模拟训练中断
        with patch.object(trainer, 'training_step') as mock_step:
            mock_step.side_effect = [
                {'total_loss': 1.0, 'policy_loss': 0.5, 'value_loss': 0.5},
                {'total_loss': 0.9, 'policy_loss': 0.4, 'value_loss': 0.5},
                KeyboardInterrupt("模拟用户中断"),  # 第三步中断
            ]
            
            with pytest.raises(KeyboardInterrupt):
                trainer.train()
        
        # 验证部分训练结果被保存
        assert hasattr(trainer, 'training_history')
        assert len(trainer.training_history.get('losses', [])) >= 2
```

## 性能测试

### 1. 训练速度测试 (test_training_speed.py)
```python
"""
训练速度性能测试
Author: sunsky
"""

import pytest
import torch
import time
import numpy as np
from unittest.mock import Mock

from src.models.networks.actor_critic import ActorCriticNetwork
from src.training.ppo_trainer import PPOTrainer

@pytest.mark.performance
class TestTrainingSpeed:
    """训练速度测试"""
    
    def test_forward_pass_speed(self, test_config):
        """测试前向传播速度"""
        model = ActorCriticNetwork(
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim'],
            hidden_dim=test_config['hidden_dim']
        )
        
        batch_size = 64
        states = torch.randn(batch_size, test_config['state_dim'])
        
        # 预热
        model.eval()
        with torch.no_grad():
            for _ in range(10):
                model(states)
        
        # 测试速度
        start_time = time.time()
        n_iterations = 1000
        
        with torch.no_grad():
            for _ in range(n_iterations):
                actor_output, critic_output = model(states)
        
        end_time = time.time()
        avg_time = (end_time - start_time) / n_iterations
        
        # 前向传播应该很快（小于1ms）
        assert avg_time < 0.001, f"前向传播过慢: {avg_time*1000:.2f}ms"
    
    def test_backward_pass_speed(self, test_config):
        """测试反向传播速度"""
        model = ActorCriticNetwork(
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim'],
            hidden_dim=test_config['hidden_dim']
        )
        
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        batch_size = 32
        
        # 预热
        for _ in range(5):
            states = torch.randn(batch_size, test_config['state_dim'])
            actor_output, critic_output = model(states)
            loss = actor_output.sum() + critic_output.sum()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # 测试速度
        start_time = time.time()
        n_iterations = 100
        
        for _ in range(n_iterations):
            states = torch.randn(batch_size, test_config['state_dim'])
            actor_output, critic_output = model(states)
            loss = actor_output.sum() + critic_output.sum()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        end_time = time.time()
        avg_time = (end_time - start_time) / n_iterations
        
        # 反向传播应该在合理时间内（小于10ms）
        assert avg_time < 0.01, f"反向传播过慢: {avg_time*1000:.2f}ms"

@pytest.mark.performance
class TestMemoryUsage:
    """内存使用测试"""
    
    def test_model_memory_footprint(self, test_config):
        """测试模型内存占用"""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # 创建模型
        model = ActorCriticNetwork(
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim'],
            hidden_dim=test_config['hidden_dim']
        )
        
        current_memory = process.memory_info().rss / 1024 / 1024  # MB
        model_memory = current_memory - initial_memory
        
        # 模型内存占用应该合理（小于50MB）
        assert model_memory < 50, f"模型内存占用过大: {model_memory:.2f}MB"
    
    def test_batch_processing_memory(self, test_config):
        """测试批处理内存使用"""
        model = ActorCriticNetwork(
            state_dim=test_config['state_dim'],
            action_dim=test_config['action_dim'],
            hidden_dim=test_config['hidden_dim']
        )
        
        # 测试不同批大小的内存使用
        batch_sizes = [1, 16, 32, 64, 128]
        memory_usage = []
        
        for batch_size in batch_sizes:
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
            states = torch.randn(batch_size, test_config['state_dim'])
            
            # 测量内存使用
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                actor_output, critic_output = model(states)
                memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
            else:
                import psutil
                import os
                process = psutil.Process(os.getpid())
                mem_before = process.memory_info().rss
                actor_output, critic_output = model(states)
                mem_after = process.memory_info().rss
                memory_mb = (mem_after - mem_before) / 1024 / 1024
            
            memory_usage.append(memory_mb)
        
        # 内存使用应该随批大小线性增长
        for i in range(1, len(memory_usage)):
            ratio = memory_usage[i] / memory_usage[0]
            expected_ratio = batch_sizes[i] / batch_sizes[0]
            
            # 允许一定的偏差
            assert ratio <= expected_ratio * 1.5, f"内存使用增长过快: {ratio} vs {expected_ratio}"

## 测试运行脚本

### run_tests.py
```python
"""
测试运行脚本
Author: sunsky
"""

import pytest
import sys
import os
import argparse
from pathlib import Path

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='运行PPO项目测试')
    
    parser.add_argument('--type', choices=['unit', 'integration', 'performance', 'all'], 
                       default='all', help='测试类型')
    parser.add_argument('--coverage', action='store_true', help='生成覆盖率报告')
    parser.add_argument('--verbose', '-v', action='store_true', help='详细输出')
    parser.add_argument('--parallel', '-n', type=int, default=1, help='并行测试进程数')
    parser.add_argument('--benchmark', action='store_true', help='运行基准测试')
    parser.add_argument('--html-report', action='store_true', help='生成HTML报告')
    
    args = parser.parse_args()
    
    # 构建pytest参数
    pytest_args = []
    
    # 测试类型
    if args.type == 'unit':
        pytest_args.extend(['-m', 'unit'])
    elif args.type == 'integration':
        pytest_args.extend(['-m', 'integration'])
    elif args.type == 'performance':
        pytest_args.extend(['-m', 'performance'])
    
    # 覆盖率
    if args.coverage:
        pytest_args.extend([
            '--cov=src',
            '--cov-report=term-missing',
            '--cov-report=xml'
        ])
        
        if args.html_report:
            pytest_args.append('--cov-report=html')
    
    # 详细输出
    if args.verbose:
        pytest_args.append('-v')
    
    # 并行测试
    if args.parallel > 1:
        pytest_args.extend(['-n', str(args.parallel)])
    
    # 基准测试
    if args.benchmark:
        pytest_args.append('--benchmark-only')
    
    # HTML报告
    if args.html_report and not args.coverage:
        pytest_args.extend(['--html=reports/test_report.html', '--self-contained-html'])
    
    # 添加测试目录
    pytest_args.append('tests/')
    
    # 运行测试
    exit_code = pytest.main(pytest_args)
    
    return exit_code

if __name__ == '__main__':
    sys.exit(main())
```

## 使用指南

### 1. 运行所有测试
```bash
python tests/run_tests.py --type all --coverage --verbose
```

### 2. 运行单元测试
```bash
python tests/run_tests.py --type unit -v
```

### 3. 运行集成测试
```bash
python tests/run_tests.py --type integration
```

### 4. 运行性能测试
```bash
python tests/run_tests.py --type performance --benchmark
```

### 5. 生成覆盖率报告
```bash
python tests/run_tests.py --coverage --html-report
```

### 6. 并行测试
```bash
python tests/run_tests.py --parallel 4
```

## 测试最佳实践

### 1. 测试命名规范
- 测试文件：`test_*.py`
- 测试类：`Test*`
- 测试方法：`test_*`

### 2. 测试组织
- 单元测试：测试单个函数/类
- 集成测试：测试模块间交互
- 端到端测试：测试完整流程

### 3. 测试数据管理
- 使用fixtures提供测试数据
- 避免硬编码测试数据
- 使用临时目录进行文件操作

### 4. 性能测试
- 使用`@pytest.mark.performance`标记
- 设置合理的性能阈值
- 考虑不同硬件环境的差异

### 5. 错误处理测试
- 测试异常情况
- 验证错误消息
- 确保资源正确清理

## 持续集成配置

### GitHub Actions配置示例
```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: [3.8, 3.9, 3.10]
    
    steps:
    - uses: actions/checkout@v2
    - name: Set up Python ${{ matrix.python-version }}
      uses: actions/setup-python@v2
      with:
        python-version: ${{ matrix.python-version }}
    
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
        pip install -r tests/requirements_test.txt
    
    - name: Run tests
      run: |
        python tests/run_tests.py --coverage --verbose
    
    - name: Upload coverage
      uses: codecov/codecov-action@v1
```

## 作者信息

**Author:** sunsky  
**创建时间:** 2025年1月  
**最后更新:** 2025年1月

## TODO

- [ ] 添加更多边界条件测试
- [ ] 实现自动化性能回归测试
- [ ] 添加GPU测试支持
- [ ] 集成更多测试工具（如mutation testing）
- [ ] 添加测试数据生成工具