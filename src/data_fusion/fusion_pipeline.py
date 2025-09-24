"""
数据融合管道模块
Author: sunsky

功能:
- 完整的数据融合管道编排
- 支持批处理和实时处理模式
- 集成数据加载、预处理、融合、验证
- 提供管道监控和错误处理

基于网络最佳实践:
- 采用管道模式实现模块化处理
- 支持异步和并行处理
- 实现完整的错误处理和恢复机制
- 提供详细的处理日志和监控

TODO:
- 添加分布式处理支持
- 实现管道缓存和增量更新
- 支持动态管道配置
- 添加性能优化和调优
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple, Any, Callable
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
import json
import asyncio
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import time
import traceback
import warnings
warnings.filterwarnings('ignore')

# 导入数据融合组件
from .data_loader import MultiStudentDataLoader, StudentDataLoader
from .data_preprocessor import DataPreprocessor, create_preprocessor
from .feature_engineer import FeatureEngineer, create_feature_engineer
from .data_fusion import DataFusionEngine, create_fusion_engine
from .data_validator import DataValidator, create_data_validator

# 配置日志
logger = logging.getLogger(__name__)

class PipelineMode(Enum):
    """管道处理模式"""
    BATCH = "batch"
    STREAMING = "streaming"
    HYBRID = "hybrid"

class PipelineStatus(Enum):
    """管道状态"""
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"

@dataclass
class PipelineStage:
    """管道阶段定义"""
    name: str
    processor: Any
    config: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    optional: bool = False
    timeout: Optional[int] = None
    retry_count: int = 0
    max_retries: int = 3

@dataclass
class PipelineResult:
    """管道执行结果"""
    stage_name: str
    status: PipelineStatus
    data: Optional[pd.DataFrame]
    metadata: Dict[str, Any]
    execution_time: float
    error_message: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

class PipelineMonitor:
    """管道监控器"""
    
    def __init__(self):
        self.stage_results = []
        self.start_time = None
        self.end_time = None
        self.total_records_processed = 0
        self.error_count = 0
        
    def start_monitoring(self):
        """开始监控"""
        self.start_time = time.time()
        self.stage_results = []
        self.error_count = 0
        logger.info("管道监控开始")
    
    def record_stage_result(self, result: PipelineResult):
        """记录阶段结果"""
        self.stage_results.append(result)
        
        if result.status == PipelineStatus.FAILED:
            self.error_count += 1
            logger.error(f"阶段 {result.stage_name} 执行失败: {result.error_message}")
        else:
            logger.info(f"阶段 {result.stage_name} 执行完成，耗时: {result.execution_time:.2f}秒")
    
    def end_monitoring(self):
        """结束监控"""
        self.end_time = time.time()
        total_time = self.end_time - self.start_time if self.start_time else 0
        
        logger.info(f"管道监控结束，总耗时: {total_time:.2f}秒")
        logger.info(f"处理记录数: {self.total_records_processed}")
        logger.info(f"错误次数: {self.error_count}")
    
    def get_monitoring_report(self) -> Dict[str, Any]:
        """获取监控报告"""
        total_time = (self.end_time - self.start_time) if (self.start_time and self.end_time) else 0
        
        return {
            'total_execution_time': total_time,
            'total_records_processed': self.total_records_processed,
            'error_count': self.error_count,
            'stage_count': len(self.stage_results),
            'successful_stages': len([r for r in self.stage_results if r.status == PipelineStatus.COMPLETED]),
            'failed_stages': len([r for r in self.stage_results if r.status == PipelineStatus.FAILED]),
            'stage_details': [
                {
                    'stage_name': r.stage_name,
                    'status': r.status.value,
                    'execution_time': r.execution_time,
                    'data_shape': r.data.shape if r.data is not None else None,
                    'error_message': r.error_message
                }
                for r in self.stage_results
            ]
        }

class BasePipelineStage(ABC):
    """管道阶段基类"""
    
    def __init__(self, name: str, config: Optional[Dict] = None):
        self.name = name
        self.config = config or {}
        self.execution_time = 0
        self.last_error = None
    
    @abstractmethod
    def process(self, data: Any, context: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        """处理数据"""
        pass
    
    def validate_input(self, data: Any) -> bool:
        """验证输入数据"""
        return data is not None
    
    def handle_error(self, error: Exception, data: Any) -> Tuple[Any, Dict[str, Any]]:
        """处理错误"""
        self.last_error = error
        logger.error(f"阶段 {self.name} 处理错误: {str(error)}")
        return None, {'error': str(error), 'stage': self.name}

class DataLoadingStage(BasePipelineStage):
    """数据加载阶段"""
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__("data_loading", config)
        self.data_loader = None
    
    def process(self, data_paths: Dict[str, Union[str, Path]], context: Dict[str, Any]) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
        """
        加载数据
        
        Args:
            data_paths: 数据路径字典
            context: 上下文信息
            
        Returns:
            Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]: 加载的数据和元数据
        """
        try:
            logger.info(f"开始加载 {len(data_paths)} 个数据集...")
            
            self.data_loader = MultiStudentDataLoader(data_paths, **self.config)
            datasets = self.data_loader.load_all()
            
            # 计算加载统计
            total_records = sum(len(df) for df in datasets.values())
            total_features = sum(len(df.columns) for df in datasets.values())
            
            metadata = {
                'datasets_loaded': len(datasets),
                'total_records': total_records,
                'total_features': total_features,
                'dataset_shapes': {name: df.shape for name, df in datasets.items()},
                'loading_config': self.config
            }
            
            logger.info(f"数据加载完成，共加载 {len(datasets)} 个数据集，{total_records} 条记录")
            
            return datasets, metadata
            
        except Exception as e:
            return self.handle_error(e, data_paths)

class DataPreprocessingStage(BasePipelineStage):
    """数据预处理阶段"""
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__("data_preprocessing", config)
        self.preprocessor = create_preprocessor(config)
    
    def process(self, datasets: Dict[str, pd.DataFrame], context: Dict[str, Any]) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
        """
        预处理数据
        
        Args:
            datasets: 原始数据集
            context: 上下文信息
            
        Returns:
            Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]: 预处理后的数据和元数据
        """
        try:
            logger.info("开始数据预处理...")
            
            preprocessed_datasets = {}
            preprocessing_reports = {}
            
            for name, dataset in datasets.items():
                logger.debug(f"预处理数据集: {name}")
                
                # 预处理单个数据集
                preprocessed_data = self.preprocessor.fit_transform(dataset)
                preprocessed_datasets[name] = preprocessed_data
                
                # 获取预处理报告
                if hasattr(self.preprocessor, 'get_preprocessing_report'):
                    preprocessing_reports[name] = self.preprocessor.get_preprocessing_report()
            
            metadata = {
                'datasets_preprocessed': len(preprocessed_datasets),
                'preprocessing_reports': preprocessing_reports,
                'preprocessing_config': self.config
            }
            
            logger.info(f"数据预处理完成，处理了 {len(preprocessed_datasets)} 个数据集")
            
            return preprocessed_datasets, metadata
            
        except Exception as e:
            return self.handle_error(e, datasets)

class DataFusionStage(BasePipelineStage):
    """数据融合阶段"""
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__("data_fusion", config)
        self.fusion_engine = create_fusion_engine(config)
    
    def process(self, datasets: Dict[str, pd.DataFrame], context: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        融合数据
        
        Args:
            datasets: 预处理后的数据集
            context: 上下文信息
            
        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]: 融合后的数据和元数据
        """
        try:
            logger.info("开始数据融合...")
            
            # 执行数据融合
            fused_data = self.fusion_engine.fuse_datasets(datasets=datasets)
            
            # 获取融合报告
            fusion_report = self.fusion_engine.get_fusion_report()
            
            metadata = {
                'fused_data_shape': fused_data.shape,
                'fusion_report': fusion_report,
                'fusion_config': self.config
            }
            
            logger.info(f"数据融合完成，融合后数据形状: {fused_data.shape}")
            
            return fused_data, metadata
            
        except Exception as e:
            return self.handle_error(e, datasets)

class FeatureEngineeringStage(BasePipelineStage):
    """特征工程阶段"""
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__("feature_engineering", config)
        self.feature_engineer = create_feature_engineer(config)
    
    def process(self, data: pd.DataFrame, context: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        特征工程
        
        Args:
            data: 融合后的数据
            context: 上下文信息
            
        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]: 特征工程后的数据和元数据
        """
        try:
            logger.info("开始特征工程...")
            
            # 执行特征工程
            engineered_data = self.feature_engineer.fit_transform(data)
            
            # 获取特征工程报告
            feature_report = self.feature_engineer.get_feature_report()
            
            metadata = {
                'original_features': len(data.columns),
                'engineered_features': len(engineered_data.columns),
                'feature_expansion_ratio': len(engineered_data.columns) / len(data.columns),
                'feature_report': feature_report,
                'feature_engineering_config': self.config
            }
            
            logger.info(f"特征工程完成，特征数: {len(data.columns)} -> {len(engineered_data.columns)}")
            
            return engineered_data, metadata
            
        except Exception as e:
            return self.handle_error(e, data)

class DataValidationStage(BasePipelineStage):
    """数据验证阶段"""
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__("data_validation", config)
        self.validator = create_data_validator(config)
    
    def process(self, data: pd.DataFrame, context: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        验证数据
        
        Args:
            data: 待验证的数据
            context: 上下文信息
            
        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]: 验证后的数据和元数据
        """
        try:
            logger.info("开始数据验证...")
            
            # 执行数据验证
            validation_report = self.validator.validate(data)
            
            # 检查验证结果
            overall_status = validation_report['validation_summary']['overall_status']
            validation_passed = overall_status in ['passed']
            
            metadata = {
                'validation_passed': validation_passed,
                'validation_report': validation_report,
                'validation_config': self.config
            }
            
            if not validation_passed:
                logger.warning(f"数据验证未完全通过，状态: {overall_status}")
            else:
                logger.info("数据验证通过")
            
            return data, metadata
            
        except Exception as e:
            return self.handle_error(e, data)

class DataFusionPipeline:
    """
    数据融合管道
    
    整合所有数据融合组件，提供完整的端到端处理管道
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化数据融合管道
        
        Args:
            config: 管道配置
        """
        self.config = config or {}
        
        # 管道配置
        self.mode = PipelineMode(self.config.get('mode', 'batch'))
        self.parallel_processing = self.config.get('parallel_processing', False)
        self.max_workers = self.config.get('max_workers', 4)
        self.enable_caching = self.config.get('enable_caching', False)
        self.cache_dir = Path(self.config.get('cache_dir', './cache'))
        
        # 管道状态
        self.status = PipelineStatus.IDLE
        self.current_stage = None
        self.pipeline_id = self._generate_pipeline_id()
        
        # 管道组件
        self.stages = self._initialize_stages()
        self.monitor = PipelineMonitor()
        
        # 执行结果
        self.execution_results = []
        self.final_data = None
        self.pipeline_metadata = {}
        
    def _generate_pipeline_id(self) -> str:
        """生成管道ID"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"pipeline_{timestamp}_{hash(str(self.config)) % 10000}"
    
    def _initialize_stages(self) -> List[PipelineStage]:
        """初始化管道阶段"""
        stages = []
        
        # 1. 数据加载阶段
        stages.append(PipelineStage(
            name="data_loading",
            processor=DataLoadingStage(self.config.get('data_loading', {})),
            config=self.config.get('data_loading', {}),
            dependencies=[],
            optional=False
        ))
        
        # 2. 数据预处理阶段
        if self.config.get('enable_preprocessing', True):
            stages.append(PipelineStage(
                name="data_preprocessing",
                processor=DataPreprocessingStage(self.config.get('data_preprocessing', {})),
                config=self.config.get('data_preprocessing', {}),
                dependencies=["data_loading"],
                optional=False
            ))
        
        # 3. 数据融合阶段
        stages.append(PipelineStage(
            name="data_fusion",
            processor=DataFusionStage(self.config.get('data_fusion', {})),
            config=self.config.get('data_fusion', {}),
            dependencies=["data_preprocessing"] if self.config.get('enable_preprocessing', True) else ["data_loading"],
            optional=False
        ))
        
        # 4. 特征工程阶段
        if self.config.get('enable_feature_engineering', True):
            stages.append(PipelineStage(
                name="feature_engineering",
                processor=FeatureEngineeringStage(self.config.get('feature_engineering', {})),
                config=self.config.get('feature_engineering', {}),
                dependencies=["data_fusion"],
                optional=False
            ))
        
        # 5. 数据验证阶段
        if self.config.get('enable_validation', True):
            stages.append(PipelineStage(
                name="data_validation",
                processor=DataValidationStage(self.config.get('data_validation', {})),
                config=self.config.get('data_validation', {}),
                dependencies=["feature_engineering"] if self.config.get('enable_feature_engineering', True) else ["data_fusion"],
                optional=True
            ))
        
        return stages
    
    def run(self, data_paths: Dict[str, Union[str, Path]]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        运行完整的数据融合管道
        
        Args:
            data_paths: 数据路径字典
            
        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]: 处理后的数据和管道报告
        """
        logger.info(f"开始运行数据融合管道 {self.pipeline_id}")
        
        try:
            # 初始化管道
            self._initialize_pipeline_run()
            
            # 执行管道阶段
            if self.parallel_processing and self.mode == PipelineMode.BATCH:
                result_data, pipeline_report = self._run_parallel_pipeline(data_paths)
            else:
                result_data, pipeline_report = self._run_sequential_pipeline(data_paths)
            
            # 完成管道执行
            self._finalize_pipeline_run(result_data, pipeline_report)
            
            logger.info(f"数据融合管道 {self.pipeline_id} 执行完成")
            
            return result_data, pipeline_report
            
        except Exception as e:
            self.status = PipelineStatus.FAILED
            logger.error(f"管道执行失败: {str(e)}")
            logger.error(traceback.format_exc())
            raise
    
    def _initialize_pipeline_run(self):
        """初始化管道运行"""
        self.status = PipelineStatus.RUNNING
        self.execution_results = []
        self.final_data = None
        self.pipeline_metadata = {}
        
        # 开始监控
        self.monitor.start_monitoring()
        
        # 创建缓存目录
        if self.enable_caching:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _run_sequential_pipeline(self, data_paths: Dict[str, Union[str, Path]]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """运行顺序管道"""
        logger.info("以顺序模式运行管道")
        
        current_data = data_paths
        stage_outputs = {}
        
        for stage in self.stages:
            try:
                # 检查依赖
                if not self._check_stage_dependencies(stage, stage_outputs):
                    if not stage.optional:
                        raise RuntimeError(f"阶段 {stage.name} 的依赖未满足")
                    else:
                        logger.warning(f"跳过可选阶段 {stage.name}，依赖未满足")
                        continue
                
                # 执行阶段
                self.current_stage = stage.name
                logger.info(f"执行阶段: {stage.name}")
                
                start_time = time.time()
                
                # 获取输入数据
                if stage.dependencies:
                    # 使用前一阶段的输出
                    last_dependency = stage.dependencies[-1]
                    input_data = stage_outputs.get(last_dependency, current_data)
                else:
                    # 使用初始输入
                    input_data = current_data
                
                # 执行处理
                output_data, metadata = stage.processor.process(input_data, {})
                
                execution_time = time.time() - start_time
                
                # 记录结果
                result = PipelineResult(
                    stage_name=stage.name,
                    status=PipelineStatus.COMPLETED,
                    data=output_data if isinstance(output_data, pd.DataFrame) else None,
                    metadata=metadata,
                    execution_time=execution_time
                )
                
                self.execution_results.append(result)
                self.monitor.record_stage_result(result)
                
                # 保存阶段输出
                stage_outputs[stage.name] = output_data
                current_data = output_data
                
                # 缓存中间结果
                if self.enable_caching:
                    self._cache_stage_result(stage.name, output_data, metadata)
                
            except Exception as e:
                # 记录错误
                result = PipelineResult(
                    stage_name=stage.name,
                    status=PipelineStatus.FAILED,
                    data=None,
                    metadata={},
                    execution_time=0,
                    error_message=str(e)
                )
                
                self.execution_results.append(result)
                self.monitor.record_stage_result(result)
                
                if not stage.optional:
                    raise
                else:
                    logger.warning(f"可选阶段 {stage.name} 执行失败，继续执行: {str(e)}")
        
        # 生成管道报告
        pipeline_report = self._generate_pipeline_report()
        
        return current_data, pipeline_report
    
    def _run_parallel_pipeline(self, data_paths: Dict[str, Union[str, Path]]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """运行并行管道"""
        logger.info("以并行模式运行管道")
        
        # 构建依赖图
        dependency_graph = self._build_dependency_graph()
        
        # 按依赖层级执行
        stage_outputs = {}
        
        for level_stages in dependency_graph:
            if len(level_stages) == 1:
                # 单个阶段，顺序执行
                stage = level_stages[0]
                output_data, metadata = self._execute_single_stage(stage, stage_outputs, data_paths)
                stage_outputs[stage.name] = output_data
            else:
                # 多个阶段，并行执行
                with ThreadPoolExecutor(max_workers=min(len(level_stages), self.max_workers)) as executor:
                    futures = []
                    
                    for stage in level_stages:
                        future = executor.submit(self._execute_single_stage, stage, stage_outputs, data_paths)
                        futures.append((stage, future))
                    
                    # 收集结果
                    for stage, future in futures:
                        try:
                            output_data, metadata = future.result(timeout=stage.timeout)
                            stage_outputs[stage.name] = output_data
                        except Exception as e:
                            logger.error(f"并行执行阶段 {stage.name} 失败: {str(e)}")
                            if not stage.optional:
                                raise
        
        # 获取最终结果
        final_stage_name = self.stages[-1].name
        final_data = stage_outputs.get(final_stage_name)
        
        # 生成管道报告
        pipeline_report = self._generate_pipeline_report()
        
        return final_data, pipeline_report
    
    def _execute_single_stage(self, stage: PipelineStage, stage_outputs: Dict[str, Any], initial_data: Any) -> Tuple[Any, Dict[str, Any]]:
        """执行单个阶段"""
        try:
            logger.info(f"执行阶段: {stage.name}")
            
            start_time = time.time()
            
            # 获取输入数据
            if stage.dependencies:
                last_dependency = stage.dependencies[-1]
                input_data = stage_outputs.get(last_dependency, initial_data)
            else:
                input_data = initial_data
            
            # 执行处理
            output_data, metadata = stage.processor.process(input_data, {})
            
            execution_time = time.time() - start_time
            
            # 记录结果
            result = PipelineResult(
                stage_name=stage.name,
                status=PipelineStatus.COMPLETED,
                data=output_data if isinstance(output_data, pd.DataFrame) else None,
                metadata=metadata,
                execution_time=execution_time
            )
            
            self.execution_results.append(result)
            self.monitor.record_stage_result(result)
            
            return output_data, metadata
            
        except Exception as e:
            # 记录错误
            result = PipelineResult(
                stage_name=stage.name,
                status=PipelineStatus.FAILED,
                data=None,
                metadata={},
                execution_time=0,
                error_message=str(e)
            )
            
            self.execution_results.append(result)
            self.monitor.record_stage_result(result)
            
            raise
    
    def _check_stage_dependencies(self, stage: PipelineStage, stage_outputs: Dict[str, Any]) -> bool:
        """检查阶段依赖"""
        for dependency in stage.dependencies:
            if dependency not in stage_outputs:
                return False
        return True
    
    def _build_dependency_graph(self) -> List[List[PipelineStage]]:
        """构建依赖图"""
        # 简化实现：按依赖层级分组
        levels = []
        remaining_stages = self.stages.copy()
        completed_stages = set()
        
        while remaining_stages:
            current_level = []
            
            for stage in remaining_stages[:]:
                # 检查依赖是否都已完成
                if all(dep in completed_stages for dep in stage.dependencies):
                    current_level.append(stage)
                    remaining_stages.remove(stage)
            
            if not current_level:
                # 循环依赖或其他问题
                raise RuntimeError("检测到循环依赖或无法解析的依赖关系")
            
            levels.append(current_level)
            completed_stages.update(stage.name for stage in current_level)
        
        return levels
    
    def _cache_stage_result(self, stage_name: str, data: Any, metadata: Dict[str, Any]):
        """缓存阶段结果"""
        try:
            cache_file = self.cache_dir / f"{self.pipeline_id}_{stage_name}.pkl"
            
            cache_data = {
                'data': data,
                'metadata': metadata,
                'timestamp': datetime.now().isoformat()
            }
            
            # 简化实现：使用pickle保存
            import pickle
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
                
            logger.debug(f"阶段 {stage_name} 结果已缓存到 {cache_file}")
            
        except Exception as e:
            logger.warning(f"缓存阶段 {stage_name} 结果失败: {str(e)}")
    
    def _finalize_pipeline_run(self, final_data: pd.DataFrame, pipeline_report: Dict[str, Any]):
        """完成管道运行"""
        self.status = PipelineStatus.COMPLETED
        self.final_data = final_data
        self.pipeline_metadata = pipeline_report
        
        # 结束监控
        self.monitor.end_monitoring()
        
        # 更新记录数
        if final_data is not None:
            self.monitor.total_records_processed = len(final_data)
    
    def _generate_pipeline_report(self) -> Dict[str, Any]:
        """生成管道报告"""
        monitoring_report = self.monitor.get_monitoring_report()
        
        report = {
            'pipeline_id': self.pipeline_id,
            'pipeline_config': self.config,
            'execution_mode': self.mode.value,
            'pipeline_status': self.status.value,
            'monitoring_report': monitoring_report,
            'stage_results': [result.__dict__ for result in self.execution_results],
            'final_data_shape': self.final_data.shape if self.final_data is not None else None,
            'execution_timestamp': datetime.now().isoformat()
        }
        
        return report
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """获取管道状态"""
        return {
            'pipeline_id': self.pipeline_id,
            'status': self.status.value,
            'current_stage': self.current_stage,
            'completed_stages': len([r for r in self.execution_results if r.status == PipelineStatus.COMPLETED]),
            'total_stages': len(self.stages),
            'execution_time': time.time() - self.monitor.start_time if self.monitor.start_time else 0
        }
    
    def save_pipeline_report(self, filepath: Union[str, Path]):
        """保存管道报告"""
        if not self.pipeline_metadata:
            raise ValueError("管道尚未执行完成，无法保存报告")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.pipeline_metadata, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info(f"管道报告已保存到: {filepath}")
    
    def save_final_data(self, filepath: Union[str, Path]):
        """保存最终数据"""
        if self.final_data is None:
            raise ValueError("管道尚未执行完成，无最终数据可保存")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # 根据文件扩展名选择保存格式
        if filepath.suffix.lower() == '.csv':
            self.final_data.to_csv(filepath, index=False, encoding='utf-8')
        elif filepath.suffix.lower() in ['.pkl', '.pickle']:
            self.final_data.to_pickle(filepath)
        elif filepath.suffix.lower() in ['.xlsx', '.xls']:
            self.final_data.to_excel(filepath, index=False)
        else:
            # 默认保存为CSV
            self.final_data.to_csv(filepath.with_suffix('.csv'), index=False, encoding='utf-8')
        
        logger.info(f"最终数据已保存到: {filepath}")

# 便捷函数
def create_fusion_pipeline(config: Optional[Dict] = None) -> DataFusionPipeline:
    """
    创建数据融合管道的便捷函数
    
    Args:
        config: 管道配置
        
    Returns:
        DataFusionPipeline: 配置好的管道
    """
    default_config = {
        'mode': 'batch',
        'parallel_processing': False,
        'max_workers': 4,
        'enable_caching': False,
        'enable_preprocessing': True,
        'enable_feature_engineering': True,
        'enable_validation': True,
        
        # 各阶段配置
        'data_loading': {},
        'data_preprocessing': {
            'handle_missing': True,
            'handle_outliers': True,
            'feature_selection': False,
            'normalization': False
        },
        'data_fusion': {
            'fusion_weights': {
                'academic_performance': 0.4,
                'lifestyle_behavior': 0.25,
                'health_status': 0.2,
                'social_background': 0.1,
                'temporal_context': 0.05
            }
        },
        'feature_engineering': {
            'enable_temporal': True,
            'enable_academic': True,
            'enable_interaction': True
        },
        'data_validation': {
            'validation_level': 'standard'
        }
    }
    
    if config:
        # 深度合并配置
        def deep_merge(base_dict, update_dict):
            for key, value in update_dict.items():
                if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                    deep_merge(base_dict[key], value)
                else:
                    base_dict[key] = value
        
        deep_merge(default_config, config)
    
    return DataFusionPipeline(default_config)

def run_student_data_fusion_pipeline(data_paths: Dict[str, Union[str, Path]], 
                                   config: Optional[Dict] = None,
                                   save_results: bool = True,
                                   output_dir: Optional[Union[str, Path]] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    运行学生数据融合管道的便捷函数
    
    Args:
        data_paths: 数据路径字典
        config: 管道配置
        save_results: 是否保存结果
        output_dir: 输出目录
        
    Returns:
        Tuple[pd.DataFrame, Dict[str, Any]]: 融合后的数据和管道报告
    """
    # 创建管道
    pipeline = create_fusion_pipeline(config)
    
    # 运行管道
    fused_data, pipeline_report = pipeline.run(data_paths)
    
    # 保存结果
    if save_results:
        output_dir = Path(output_dir) if output_dir else Path('./output')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存数据
        data_file = output_dir / f"fused_student_data_{pipeline.pipeline_id}.csv"
        pipeline.save_final_data(data_file)
        
        # 保存报告
        report_file = output_dir / f"pipeline_report_{pipeline.pipeline_id}.json"
        pipeline.save_pipeline_report(report_file)
        
        logger.info(f"结果已保存到: {output_dir}")
    
    return fused_data, pipeline_report

# 异步管道支持
class AsyncDataFusionPipeline(DataFusionPipeline):
    """异步数据融合管道"""
    
    async def run_async(self, data_paths: Dict[str, Union[str, Path]]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """异步运行管道"""
        logger.info(f"开始异步运行数据融合管道 {self.pipeline_id}")
        
        # 在线程池中运行同步管道
        loop = asyncio.get_event_loop()
        
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self.run, data_paths)
            result = await loop.run_in_executor(None, lambda: future.result())
        
        return result

async def run_async_student_data_fusion_pipeline(data_paths: Dict[str, Union[str, Path]], 
                                               config: Optional[Dict] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """异步运行学生数据融合管道"""
    pipeline = AsyncDataFusionPipeline(config or {})
    return await pipeline.run_async(data_paths)