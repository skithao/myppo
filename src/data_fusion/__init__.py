"""
数据融合模块
Author: sunsky

功能:
- 多源异构数据加载和预处理
- 智能数据融合和特征工程
- 数据质量验证和评估
- 统一的22维特征空间构建

核心组件:
- DataLoader: 数据加载器，支持多种格式
- DataPreprocessor: 数据预处理器，包含清洗和标准化
- FeatureEngineer: 特征工程器，生成和选择特征
- DataFusion: 数据融合器，整合多源数据
- DataValidator: 数据验证器，质量检查和评估
- FusionPipeline: 完整的数据融合管道

使用示例:
```python
from src.data_fusion import (
    MultiStudentDataLoader, 
    create_fusion_pipeline,
    run_student_data_fusion_pipeline
)

# 方式1: 使用完整管道
data_paths = {
    'habits': 'data/student-habits.csv',
    'health': 'data/student-health.csv',
    'lifestyle': 'data/student-lifestyle.csv'
}

fused_data, report = run_student_data_fusion_pipeline(data_paths)

# 方式2: 自定义管道
pipeline = create_fusion_pipeline({
    'enable_validation': True,
    'parallel_processing': True
})

fused_data, report = pipeline.run(data_paths)
```

基于网络最佳实践:
- 采用分层融合架构处理异构数据
- 实现自适应特征对齐和映射
- 支持多模态数据融合策略
- 提供完整的数据血缘追踪
"""

# 版本信息
__version__ = "1.0.0"
__author__ = "sunsky"

# 导入核心模块
from .data_loader import (
    DataLoader, 
    StudentDataLoader, 
    MultiStudentDataLoader,
    load_student_data,
    load_multiple_students
)

from .data_preprocessor import (
    DataPreprocessor,
    LayeredNormalizer,
    IntelligentFeatureSelector,
    AdvancedImputer,
    OutlierDetector,
    create_preprocessor,
    preprocess_student_data
)

from .feature_engineer import (
    FeatureEngineer,
    TemporalFeatureEngineer,
    AcademicFeatureEngineer,
    InteractionFeatureEngineer,
    create_feature_engineer,
    engineer_student_features
)

from .data_fusion import (
    DataFusionEngine,
    HierarchicalFusionStrategy,
    create_fusion_engine,
    fuse_student_datasets
)

from .data_validator import (
    DataValidator,
    CompletenessValidator,
    ConsistencyValidator,
    QualityValidator,
    ValidationResult,
    ValidationStatus,
    ValidationLevel,
    create_data_validator,
    validate_student_data
)

from .fusion_pipeline import (
    DataFusionPipeline,
    AsyncDataFusionPipeline,
    PipelineMode,
    PipelineStatus,
    create_fusion_pipeline,
    run_student_data_fusion_pipeline,
    run_async_student_data_fusion_pipeline
)

# 便捷导入
__all__ = [
    # 数据加载
    'DataLoader',
    'StudentDataLoader', 
    'MultiStudentDataLoader',
    'load_student_data',
    'load_multiple_students',
    
    # 数据预处理
    'DataPreprocessor',
    'LayeredNormalizer',
    'IntelligentFeatureSelector',
    'AdvancedImputer',
    'OutlierDetector',
    'create_preprocessor',
    'preprocess_student_data',
    
    # 特征工程
    'FeatureEngineer',
    'TemporalFeatureEngineer',
    'AcademicFeatureEngineer',
    'InteractionFeatureEngineer',
    'create_feature_engineer',
    'engineer_student_features',
    
    # 数据融合
    'DataFusionEngine',
    'HierarchicalFusionStrategy',
    'create_fusion_engine',
    'fuse_student_datasets',
    
    # 数据验证
    'DataValidator',
    'CompletenessValidator',
    'ConsistencyValidator',
    'QualityValidator',
    'ValidationResult',
    'ValidationStatus',
    'ValidationLevel',
    'create_data_validator',
    'validate_student_data',
    
    # 融合管道
    'DataFusionPipeline',
    'AsyncDataFusionPipeline',
    'PipelineMode',
    'PipelineStatus',
    'create_fusion_pipeline',
    'run_student_data_fusion_pipeline',
    'run_async_student_data_fusion_pipeline'
]

# 模块级配置
import logging
logging.getLogger(__name__).addHandler(logging.NullHandler())

# 设置默认配置
DEFAULT_CONFIG = {
    'data_fusion': {
        'enable_preprocessing': True,
        'enable_feature_engineering': True,
        'enable_validation': True,
        'target_features': 22,
        'fusion_strategy': 'hierarchical'
    },
    'preprocessing': {
        'handle_missing': True,
        'handle_outliers': True,
        'normalization_strategy': 'layered'
    },
    'feature_engineering': {
        'enable_temporal': True,
        'enable_academic': True,
        'enable_interaction': True
    },
    'validation': {
        'validation_level': 'standard',
        'quality_threshold': 0.8
    }
}