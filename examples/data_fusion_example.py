"""
数据融合模块使用示例
Author: sunsky

本示例展示如何使用数据融合模块处理多源学生数据，
包括数据加载、预处理、融合、特征工程和验证的完整流程。

运行方式:
python examples/data_fusion_example.py
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import logging

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 导入数据融合模块
from src.data_fusion import (
    # 完整管道
    create_fusion_pipeline,
    run_student_data_fusion_pipeline,
    
    # 单独组件
    MultiStudentDataLoader,
    create_preprocessor,
    create_feature_engineer,
    create_fusion_engine,
    create_data_validator,
    
    # 工具类
    PipelineMode,
    ValidationLevel
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_sample_data():
    """创建示例数据集"""
    logger.info("创建示例数据集...")
    
    # 创建数据目录
    data_dir = project_root / "examples" / "sample_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # 生成示例数据
    np.random.seed(42)
    n_students = 100
    
    # 数据集1: 学生习惯和学术表现
    habits_data = pd.DataFrame({
        'student_id': range(1, n_students + 1),
        'math_score': np.random.normal(75, 15, n_students).clip(0, 100),
        'reading_score': np.random.normal(72, 12, n_students).clip(0, 100),
        'writing_score': np.random.normal(70, 14, n_students).clip(0, 100),
        'parental_education': np.random.choice(['high_school', 'bachelor', 'master'], n_students),
        'lunch_type': np.random.choice(['standard', 'free_reduced'], n_students)
    })
    
    # 数据集2: 健康和出勤
    health_data = pd.DataFrame({
        'student_id': range(1, n_students + 1),
        'health_status': np.random.choice(['excellent', 'good', 'fair'], n_students),
        'attendance_rate': np.random.uniform(0.7, 1.0, n_students),
        'medical_visits': np.random.poisson(2, n_students),
        'absence_days': np.random.poisson(3, n_students)
    })
    
    # 数据集3: 生活方式
    lifestyle_data = pd.DataFrame({
        'student_id': range(1, n_students + 1),
        'study_time': np.random.normal(6, 2, n_students).clip(1, 12),
        'exercise_hours': np.random.normal(3, 1.5, n_students).clip(0, 8),
        'social_time': np.random.normal(4, 2, n_students).clip(0, 10),
        'screen_time': np.random.normal(5, 2, n_students).clip(1, 12)
    })
    
    # 数据集4: 睡眠模式
    sleep_data = pd.DataFrame({
        'student_id': range(1, n_students + 1),
        'sleep_hours': np.random.normal(7.5, 1.2, n_students).clip(5, 10),
        'sleep_quality': np.random.randint(1, 6, n_students),
        'bedtime_hour': np.random.randint(21, 25, n_students),
        'wakeup_hour': np.random.randint(6, 9, n_students)
    })
    
    # 数据集5: 成绩数据
    grading_data = pd.DataFrame({
        'student_id': range(1, n_students + 1),
        'homework_completion': np.random.uniform(0.6, 1.0, n_students),
        'math_score': habits_data['math_score'] + np.random.normal(0, 5, n_students),  # 添加一些变化
        'english_score': habits_data['reading_score'] + np.random.normal(0, 3, n_students)
    })
    
    # 数据集6: 学生表现
    performance_data = pd.DataFrame({
        'student_id': range(1, n_students + 1),
        'math_score': habits_data['math_score'] + np.random.normal(0, 3, n_students),
        'reading_score': habits_data['reading_score'] + np.random.normal(0, 4, n_students),
        'writing_score': habits_data['writing_score'] + np.random.normal(0, 3, n_students),
        'parental_education': habits_data['parental_education'],
        'lunch_type': habits_data['lunch_type']
    })
    
    # 保存数据集
    datasets = {
        'student-habits-and-academic-performance': habits_data,
        'student-health-and-attendance-data': health_data,
        'student-lifestyle-dataset': lifestyle_data,
        'student-sleep-patterns': sleep_data,
        'students-grading-dataset': grading_data,
        'students-performance-dataset': performance_data
    }
    
    data_paths = {}
    for name, df in datasets.items():
        file_path = data_dir / f"{name}.csv"
        df.to_csv(file_path, index=False)
        data_paths[name] = str(file_path)
        logger.info(f"保存数据集: {name} ({df.shape})")
    
    return data_paths

def example_1_simple_pipeline():
    """示例1: 使用简单管道进行数据融合"""
    logger.info("=" * 60)
    logger.info("示例1: 使用简单管道进行数据融合")
    logger.info("=" * 60)
    
    # 创建示例数据
    data_paths = create_sample_data()
    
    # 使用默认配置运行管道
    try:
        fused_data, report = run_student_data_fusion_pipeline(
            data_paths=data_paths,
            save_results=True,
            output_dir=project_root / "examples" / "output"
        )
        
        logger.info(f"融合完成！数据形状: {fused_data.shape}")
        logger.info(f"特征列: {list(fused_data.columns)}")
        logger.info(f"管道状态: {report['pipeline_status']}")
        logger.info(f"总执行时间: {report['monitoring_report']['total_execution_time']:.2f}秒")
        
        return fused_data, report
        
    except Exception as e:
        logger.error(f"管道执行失败: {str(e)}")
        raise

def example_2_custom_pipeline():
    """示例2: 使用自定义配置的管道"""
    logger.info("=" * 60)
    logger.info("示例2: 使用自定义配置的管道")
    logger.info("=" * 60)
    
    # 创建示例数据
    data_paths = create_sample_data()
    
    # 自定义配置
    custom_config = {
        'mode': 'batch',
        'parallel_processing': True,
        'max_workers': 2,
        'enable_validation': True,
        
        # 预处理配置
        'data_preprocessing': {
            'handle_missing': True,
            'handle_outliers': True,
            'imputation_strategy': 'auto',
            'outlier_method': 'iqr'
        },
        
        # 特征工程配置
        'feature_engineering': {
            'enable_temporal': True,
            'enable_academic': True,
            'enable_interaction': True,
            'temporal': {
                'time_features': [
                    'day_of_week', 'week_of_semester', 'semester_progress',
                    'is_weekend', 'is_exam_period'
                ]
            },
            'academic': {
                'gpa_scale': 4.0,
                'score_weights': {
                    'math_score': 0.4,
                    'reading_score': 0.3,
                    'writing_score': 0.3
                }
            }
        },
        
        # 验证配置
        'data_validation': {
            'validation_level': 'comprehensive',
            'completeness': {
                'completeness_thresholds': {
                    'critical': 0.95,
                    'important': 0.85,
                    'optional': 0.70
                }
            }
        }
    }
    
    # 创建自定义管道
    pipeline = create_fusion_pipeline(custom_config)
    
    try:
        # 运行管道
        fused_data, report = pipeline.run(data_paths)
        
        logger.info(f"自定义管道融合完成！数据形状: {fused_data.shape}")
        logger.info(f"验证状态: {report['stage_results'][-1]['metadata'].get('validation_passed', 'N/A')}")
        
        # 保存结果
        output_dir = project_root / "examples" / "output"
        pipeline.save_final_data(output_dir / "custom_fused_data.csv")
        pipeline.save_pipeline_report(output_dir / "custom_pipeline_report.json")
        
        return fused_data, report
        
    except Exception as e:
        logger.error(f"自定义管道执行失败: {str(e)}")
        raise

def example_3_component_usage():
    """示例3: 单独使用各个组件"""
    logger.info("=" * 60)
    logger.info("示例3: 单独使用各个组件")
    logger.info("=" * 60)
    
    # 创建示例数据
    data_paths = create_sample_data()
    
    try:
        # 1. 数据加载
        logger.info("步骤1: 数据加载")
        loader = MultiStudentDataLoader(data_paths)
        datasets = loader.load_all()
        logger.info(f"加载了 {len(datasets)} 个数据集")
        
        # 2. 数据预处理
        logger.info("步骤2: 数据预处理")
        preprocessor = create_preprocessor({
            'handle_missing': True,
            'handle_outliers': True,
            'normalization': False  # 在融合后进行
        })
        
        preprocessed_datasets = {}
        for name, dataset in datasets.items():
            preprocessed_data = preprocessor.fit_transform(dataset)
            preprocessed_datasets[name] = preprocessed_data
            logger.info(f"预处理 {name}: {dataset.shape} -> {preprocessed_data.shape}")
        
        # 3. 数据融合
        logger.info("步骤3: 数据融合")
        fusion_engine = create_fusion_engine({
            'fusion_weights': {
                'academic_performance': 0.4,
                'lifestyle_behavior': 0.25,
                'health_status': 0.2,
                'social_background': 0.1,
                'temporal_context': 0.05
            }
        })
        
        fused_data = fusion_engine.fuse_datasets(datasets=preprocessed_datasets)
        logger.info(f"融合后数据形状: {fused_data.shape}")
        
        # 4. 特征工程
        logger.info("步骤4: 特征工程")
        feature_engineer = create_feature_engineer({
            'enable_temporal': True,
            'enable_academic': True,
            'enable_interaction': True
        })
        
        engineered_data = feature_engineer.fit_transform(fused_data)
        logger.info(f"特征工程后数据形状: {engineered_data.shape}")
        
        # 5. 数据验证
        logger.info("步骤5: 数据验证")
        validator = create_data_validator({
            'validation_level': 'standard'
        })
        
        validation_report = validator.validate(engineered_data)
        logger.info(f"验证状态: {validation_report['validation_summary']['overall_status']}")
        logger.info(f"验证分数: {validation_report['validation_summary']['average_score']:.3f}")
        
        return engineered_data, validation_report
        
    except Exception as e:
        logger.error(f"组件使用示例失败: {str(e)}")
        raise

def example_4_data_quality_analysis():
    """示例4: 数据质量分析"""
    logger.info("=" * 60)
    logger.info("示例4: 数据质量分析")
    logger.info("=" * 60)
    
    # 创建示例数据
    data_paths = create_sample_data()
    
    # 运行管道获取数据
    fused_data, report = run_student_data_fusion_pipeline(data_paths)
    
    # 详细的数据质量分析
    validator = create_data_validator({
        'validation_level': 'comprehensive'
    })
    
    validation_report = validator.validate(fused_data)
    
    # 打印详细的质量报告
    logger.info("数据质量分析结果:")
    logger.info("-" * 40)
    
    summary = validation_report['validation_summary']
    logger.info(f"总体状态: {summary['overall_status']}")
    logger.info(f"验证规则总数: {summary['total_rules']}")
    logger.info(f"通过规则数: {summary['passed_rules']}")
    logger.info(f"警告规则数: {summary['warning_rules']}")
    logger.info(f"失败规则数: {summary['failed_rules']}")
    logger.info(f"通过率: {summary['pass_rate']:.2%}")
    logger.info(f"平均分数: {summary['average_score']:.3f}")
    
    # 质量指标
    quality_metrics = validation_report['data_quality_metrics']
    logger.info("\n数据质量指标:")
    logger.info("-" * 40)
    for metric, value in quality_metrics.items():
        logger.info(f"{metric}: {value:.3f}")
    
    # 改进建议
    recommendations = validation_report['recommendations']
    if recommendations:
        logger.info("\n改进建议:")
        logger.info("-" * 40)
        for i, rec in enumerate(recommendations, 1):
            logger.info(f"{i}. [{rec['type']}] {rec['message']}")
            logger.info(f"   行动: {rec['action']}")
    
    return validation_report

def main():
    """主函数"""
    logger.info("开始数据融合模块示例演示")
    
    try:
        # 示例1: 简单管道
        example_1_simple_pipeline()
        
        # 示例2: 自定义管道
        example_2_custom_pipeline()
        
        # 示例3: 组件使用
        example_3_component_usage()
        
        # 示例4: 数据质量分析
        example_4_data_quality_analysis()
        
        logger.info("所有示例执行完成！")
        
    except Exception as e:
        logger.error(f"示例执行失败: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    main()