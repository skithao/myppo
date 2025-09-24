r"""
数据融合执行脚本
Author: sunsky

功能:
- 执行完整的数据融合管道
- 将源数据目录下的学生数据集处理到当前项目
- 生成22维特征空间用于PPO算法训练

运行方式:
python run_data_fusion.py
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import logging
from datetime import datetime

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# 导入数据融合模块
from src.data_fusion import (
    run_student_data_fusion_pipeline,
    create_fusion_pipeline,
    ValidationLevel
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/data_fusion.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def setup_directories():
    """设置必要的目录结构"""
    directories = [
        'logs',
        'data/processed',
        'data/fused',
        'reports'
    ]
    
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        logger.info(f"创建目录: {dir_path}")

def get_source_data_paths():
    """获取源数据路径"""
    source_dir = Path(r"s:\xxq\PPO\data")
    
    # 定义数据集映射
    dataset_mapping = {
        'student-habits-and-academic-performance': 'student-habits-and-academic-performance-dataset_sample.csv',
        'student-health-and-attendance': 'student-health-and-attendance-data_sample.csv',
        'student-lifestyle': 'student-lifestyle-dataset_sample.csv',
        'student-sleep-patterns': 'student-sleep-patterns_sample.csv',
        'students-grading': 'students-grading-dataset_sample.csv',
        'students-performance': 'students-performance-dataset_sample.csv'
    }
    
    data_paths = {}
    
    for dataset_name, filename in dataset_mapping.items():
        # 构建完整路径
        dataset_dir = source_dir / f"{dataset_name}-dataset" if not dataset_name.endswith('-dataset') else source_dir / dataset_name
        if not dataset_dir.exists():
            # 尝试其他可能的目录名
            for potential_dir in source_dir.iterdir():
                if potential_dir.is_dir() and dataset_name.replace('-', '') in potential_dir.name.replace('-', ''):
                    dataset_dir = potential_dir
                    break
        
        file_path = dataset_dir / filename
        
        if file_path.exists():
            data_paths[dataset_name] = str(file_path)
            logger.info(f"找到数据集: {dataset_name} -> {file_path}")
        else:
            logger.warning(f"数据集文件不存在: {file_path}")
    
    return data_paths

def validate_source_data(data_paths):
    """验证源数据的有效性"""
    logger.info("验证源数据...")
    
    valid_datasets = {}
    
    for name, path in data_paths.items():
        try:
            # 读取数据进行基本验证
            df = pd.read_csv(path)
            
            # 检查数据基本信息
            logger.info(f"数据集 {name}:")
            logger.info(f"  - 形状: {df.shape}")
            logger.info(f"  - 列名: {list(df.columns)}")
            logger.info(f"  - 缺失值: {df.isnull().sum().sum()}")
            
            # 检查是否有学生ID相关列
            id_columns = [col for col in df.columns if 'id' in col.lower() or 'student' in col.lower()]
            if not id_columns:
                # 如果没有ID列，创建一个
                df['student_id'] = range(1, len(df) + 1)
                logger.info(f"  - 为数据集 {name} 创建了 student_id 列")
                
                # 保存修改后的数据
                df.to_csv(path, index=False)
            
            valid_datasets[name] = path
            
        except Exception as e:
            logger.error(f"验证数据集 {name} 失败: {str(e)}")
    
    return valid_datasets

def run_fusion_pipeline(data_paths):
    """运行数据融合管道"""
    logger.info("=" * 60)
    logger.info("开始执行数据融合管道")
    logger.info("=" * 60)
    
    # 配置融合管道
    fusion_config = {
        'mode': 'batch',
        'parallel_processing': False,  # 在Windows上使用单线程模式
        'enable_validation': True,
        'enable_preprocessing': True,
        'enable_feature_engineering': True,
        
        # 数据预处理配置
        'data_preprocessing': {
            'handle_missing': True,
            'handle_outliers': True,
            'imputation_strategy': 'auto',
            'outlier_method': 'iqr',
            'outlier_action': 'clip'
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
        
        # 数据融合配置
        'data_fusion': {
            'fusion_weights': {
                'academic_performance': 0.4,
                'lifestyle_behavior': 0.25,
                'health_status': 0.2,
                'social_background': 0.1,
                'temporal_context': 0.05
            }
        },
        
        # 验证配置
        'data_validation': {
            'validation_level': 'standard',
            'completeness': {
                'completeness_thresholds': {
                    'critical': 0.90,
                    'important': 0.80,
                    'optional': 0.70
                }
            }
        }
    }
    
    try:
        # 运行融合管道
        fused_data, pipeline_report = run_student_data_fusion_pipeline(
            data_paths=data_paths,
            config=fusion_config,
            save_results=True,
            output_dir=Path("data/fused")
        )
        
        logger.info("数据融合管道执行成功！")
        logger.info(f"融合后数据形状: {fused_data.shape}")
        logger.info(f"特征列数: {len(fused_data.columns)}")
        logger.info(f"管道状态: {pipeline_report['pipeline_status']}")
        
        # 显示特征列表
        logger.info("生成的特征列:")
        for i, col in enumerate(fused_data.columns, 1):
            logger.info(f"  {i:2d}. {col}")
        
        # 保存到项目数据目录
        output_file = Path("data/processed/student_data_22d.csv")
        fused_data.to_csv(output_file, index=False, encoding='utf-8')
        logger.info(f"融合数据已保存到: {output_file}")
        
        # 生成数据摘要
        generate_data_summary(fused_data, pipeline_report)
        
        return fused_data, pipeline_report
        
    except Exception as e:
        logger.error(f"数据融合管道执行失败: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        raise

def generate_data_summary(fused_data, pipeline_report):
    """生成数据摘要报告"""
    logger.info("生成数据摘要报告...")
    
    # 基本统计信息
    summary = {
        'data_info': {
            'shape': fused_data.shape,
            'columns': list(fused_data.columns),
            'dtypes': fused_data.dtypes.to_dict(),
            'memory_usage': f"{fused_data.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB"
        },
        'data_quality': {
            'missing_values': fused_data.isnull().sum().to_dict(),
            'duplicate_rows': int(fused_data.duplicated().sum()),
            'unique_students': int(fused_data['student_id'].nunique()) if 'student_id' in fused_data.columns else len(fused_data)
        },
        'feature_statistics': {},
        'pipeline_info': {
            'execution_time': pipeline_report.get('monitoring_report', {}).get('total_execution_time', 0),
            'pipeline_status': pipeline_report.get('pipeline_status', 'unknown'),
            'validation_passed': any(
                stage.get('metadata', {}).get('validation_passed', False) 
                for stage in pipeline_report.get('stage_results', [])
            )
        }
    }
    
    # 数值特征统计
    numeric_features = fused_data.select_dtypes(include=[np.number]).columns
    for col in numeric_features:
        summary['feature_statistics'][col] = {
            'mean': float(fused_data[col].mean()),
            'std': float(fused_data[col].std()),
            'min': float(fused_data[col].min()),
            'max': float(fused_data[col].max()),
            'missing_count': int(fused_data[col].isnull().sum())
        }
    
    # 保存摘要报告
    import json
    summary_file = Path("reports/data_fusion_summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    
    logger.info(f"数据摘要报告已保存到: {summary_file}")
    
    # 打印关键信息
    logger.info("=" * 40)
    logger.info("数据融合摘要")
    logger.info("=" * 40)
    logger.info(f"数据形状: {summary['data_info']['shape']}")
    logger.info(f"特征数量: {len(summary['data_info']['columns'])}")
    logger.info(f"学生数量: {summary['data_quality']['unique_students']}")
    logger.info(f"缺失值总数: {sum(summary['data_quality']['missing_values'].values())}")
    logger.info(f"重复行数: {summary['data_quality']['duplicate_rows']}")
    logger.info(f"内存使用: {summary['data_info']['memory_usage']}")
    logger.info(f"执行时间: {summary['pipeline_info']['execution_time']:.2f}秒")
    logger.info(f"验证状态: {'通过' if summary['pipeline_info']['validation_passed'] else '未通过'}")

def main():
    """主函数"""
    logger.info("开始执行数据融合任务")
    logger.info(f"执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # 1. 设置目录结构
        setup_directories()
        
        # 2. 获取源数据路径
        data_paths = get_source_data_paths()
        
        if not data_paths:
            logger.error("未找到任何有效的数据集文件")
            return
        
        logger.info(f"找到 {len(data_paths)} 个数据集")
        
        # 3. 验证源数据
        valid_data_paths = validate_source_data(data_paths)
        
        if not valid_data_paths:
            logger.error("没有有效的数据集可以处理")
            return
        
        # 4. 运行融合管道
        fused_data, pipeline_report = run_fusion_pipeline(valid_data_paths)
        
        logger.info("数据融合任务执行完成！")
        logger.info("=" * 60)
        logger.info("输出文件:")
        logger.info("- 融合数据: data/processed/student_data_22d.csv")
        logger.info("- 摘要报告: reports/data_fusion_summary.json")
        logger.info("- 详细报告: data/fused/pipeline_report_*.json")
        logger.info("- 日志文件: logs/data_fusion.log")
        
    except Exception as e:
        logger.error(f"数据融合任务执行失败: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)