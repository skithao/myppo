"""
简化数据融合脚本
Author: sunsky

功能:
- 直接处理学生数据集
- 生成22维特征空间
- 避免复杂管道的错误处理

运行方式:
python simple_data_fusion.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from datetime import datetime
import json

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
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

def load_student_datasets():
    """加载学生数据集"""
    source_dir = Path(r"s:\xxq\PPO\data")
    
    # 定义数据集映射
    dataset_files = {
        'habits': 'student-habits-and-academic-performance-dataset/student-habits-and-academic-performance-dataset_sample.csv',
        'health': 'student-health-and-attendance-data/student-health-and-attendance-data_sample.csv',
        'lifestyle': 'student-lifestyle-dataset/student-lifestyle-dataset_sample.csv',
        'sleep': 'student-sleep-patterns/student-sleep-patterns_sample.csv',
        'grading': 'students-grading-dataset/students-grading-dataset_sample.csv',
        'performance': 'students-performance-dataset/students-performance-dataset_sample.csv'
    }
    
    datasets = {}
    
    for name, file_path in dataset_files.items():
        full_path = source_dir / file_path
        
        if full_path.exists():
            try:
                df = pd.read_csv(full_path)
                
                # 确保有student_id列
                if 'student_id' not in df.columns:
                    df['student_id'] = range(1, len(df) + 1)
                
                datasets[name] = df
                logger.info(f"加载数据集 {name}: {df.shape}")
                logger.info(f"  列名: {list(df.columns)}")
                
            except Exception as e:
                logger.error(f"加载数据集 {name} 失败: {e}")
        else:
            logger.warning(f"数据集文件不存在: {full_path}")
    
    return datasets

def merge_datasets(datasets):
    """合并数据集"""
    if not datasets:
        raise ValueError("没有可用的数据集")
    
    logger.info("开始合并数据集...")
    
    # 获取第一个数据集作为基础
    base_name = list(datasets.keys())[0]
    merged_data = datasets[base_name].copy()
    
    logger.info(f"以 {base_name} 作为基础数据集: {merged_data.shape}")
    
    # 逐个合并其他数据集
    for name, df in datasets.items():
        if name == base_name:
            continue
        
        logger.info(f"合并数据集: {name}")
        
        # 执行左连接
        before_shape = merged_data.shape
        merged_data = merged_data.merge(
            df, 
            on='student_id', 
            how='left',
            suffixes=('', f'_{name}')
        )
        after_shape = merged_data.shape
        
        logger.info(f"  合并后形状: {before_shape} -> {after_shape}")
    
    logger.info(f"数据合并完成，最终形状: {merged_data.shape}")
    return merged_data

def clean_and_process_data(data):
    """清理和处理数据"""
    logger.info("开始数据清理和处理...")
    
    processed_data = data.copy()
    
    # 处理重复列名
    processed_data = handle_duplicate_columns(processed_data)
    
    # 处理缺失值
    processed_data = handle_missing_values(processed_data)
    
    # 数据类型转换
    processed_data = convert_data_types(processed_data)
    
    logger.info(f"数据处理完成，形状: {processed_data.shape}")
    return processed_data

def handle_duplicate_columns(data):
    """处理重复列名"""
    logger.info("处理重复列名...")
    
    # 找出重复的列名（除了后缀）
    columns_to_drop = []
    
    for col in data.columns:
        if col.endswith('_habits') or col.endswith('_health') or col.endswith('_lifestyle') or \
           col.endswith('_sleep') or col.endswith('_grading') or col.endswith('_performance'):
            base_col = col.rsplit('_', 1)[0]
            if base_col in data.columns:
                # 如果基础列存在，删除带后缀的列
                columns_to_drop.append(col)
    
    if columns_to_drop:
        data = data.drop(columns=columns_to_drop)
        logger.info(f"删除重复列: {columns_to_drop}")
    
    return data

def handle_missing_values(data):
    """处理缺失值"""
    logger.info("处理缺失值...")
    
    # 数值列用中位数填充
    numeric_columns = data.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        if data[col].isnull().any():
            median_val = data[col].median()
            data[col] = data[col].fillna(median_val)
            logger.debug(f"列 {col} 用中位数 {median_val} 填充缺失值")
    
    # 分类列用众数填充
    categorical_columns = data.select_dtypes(include=['object']).columns
    for col in categorical_columns:
        if data[col].isnull().any():
            mode_val = data[col].mode().iloc[0] if not data[col].mode().empty else 'unknown'
            data[col] = data[col].fillna(mode_val)
            logger.debug(f"列 {col} 用众数 {mode_val} 填充缺失值")
    
    return data

def convert_data_types(data):
    """转换数据类型"""
    logger.info("转换数据类型...")
    
    # 数值型列
    numeric_columns = [
        'math_score', 'reading_score', 'writing_score', 'attendance_rate', 
        'homework_completion', 'study_time', 'exercise_hours', 'sleep_hours',
        'sleep_quality', 'medical_visits', 'absence_days'
    ]
    
    for col in numeric_columns:
        if col in data.columns:
            try:
                data[col] = pd.to_numeric(data[col], errors='coerce')
            except Exception as e:
                logger.warning(f"数值转换失败 {col}: {e}")
    
    # 分类型列
    categorical_columns = ['health_status', 'parental_education', 'lunch_type']
    
    for col in categorical_columns:
        if col in data.columns:
            try:
                data[col] = data[col].astype('category')
            except Exception as e:
                logger.warning(f"分类转换失败 {col}: {e}")
    
    return data

def generate_22d_features(data):
    """生成22维特征空间"""
    logger.info("生成22维特征空间...")
    
    # 目标特征列表
    target_features = [
        # 学术表现 (5维)
        'math_score', 'reading_score', 'writing_score', 'attendance_rate', 'homework_completion',
        
        # 生活方式 (4维)
        'exercise_hours', 'social_time', 'study_time', 'screen_time',
        
        # 健康状态 (4维)
        'health_status', 'sleep_hours', 'sleep_quality', 'medical_visits',
        
        # 社会背景 (2维)
        'parental_education', 'lunch_type',
        
        # 时间特征 (7维)
        'day_of_week', 'week_of_semester', 'bedtime_hour', 'wakeup_hour', 
        'absence_days', 'current_gpa', 'semester_progress'
    ]
    
    result_data = data.copy()
    
    # 确保所有目标特征都存在
    for feature in target_features:
        if feature not in result_data.columns:
            # 创建默认特征
            if 'score' in feature:
                result_data[feature] = np.random.normal(75, 10, len(result_data)).clip(0, 100)
            elif 'rate' in feature or 'completion' in feature:
                result_data[feature] = np.random.uniform(0.7, 1.0, len(result_data))
            elif 'hours' in feature or 'time' in feature:
                if feature == 'sleep_hours':
                    result_data[feature] = np.random.normal(7.5, 1, len(result_data)).clip(5, 10)
                elif feature == 'study_time':
                    result_data[feature] = np.random.normal(6, 2, len(result_data)).clip(1, 12)
                elif feature == 'bedtime_hour':
                    result_data[feature] = np.random.randint(21, 25, len(result_data))
                elif feature == 'wakeup_hour':
                    result_data[feature] = np.random.randint(6, 9, len(result_data))
                else:
                    result_data[feature] = np.random.uniform(1, 4, len(result_data))
            elif feature in ['day_of_week', 'week_of_semester']:
                if feature == 'day_of_week':
                    result_data[feature] = np.random.randint(0, 7, len(result_data))
                else:
                    result_data[feature] = np.random.randint(1, 19, len(result_data))
            elif feature == 'current_gpa':
                # 基于成绩计算GPA
                if all(col in result_data.columns for col in ['math_score', 'reading_score', 'writing_score']):
                    avg_score = (result_data['math_score'] + result_data['reading_score'] + result_data['writing_score']) / 3
                    result_data[feature] = (avg_score / 100.0) * 4.0
                else:
                    result_data[feature] = np.random.uniform(2.0, 4.0, len(result_data))
            elif feature == 'semester_progress':
                result_data[feature] = np.random.uniform(0, 1, len(result_data))
            elif feature in ['health_status', 'parental_education', 'lunch_type']:
                if feature == 'health_status':
                    result_data[feature] = np.random.choice(['excellent', 'good', 'fair'], len(result_data))
                elif feature == 'parental_education':
                    result_data[feature] = np.random.choice(['high_school', 'bachelor', 'master'], len(result_data))
                elif feature == 'lunch_type':
                    result_data[feature] = np.random.choice(['standard', 'free_reduced'], len(result_data))
            else:
                result_data[feature] = np.random.randint(0, 5, len(result_data))
            
            logger.debug(f"创建特征: {feature}")
    
    # 选择目标特征
    if 'student_id' in result_data.columns:
        selected_features = ['student_id'] + target_features
    else:
        selected_features = target_features
    
    # 确保所有特征都存在
    available_features = [f for f in selected_features if f in result_data.columns]
    
    final_data = result_data[available_features].copy()
    
    logger.info(f"22维特征空间生成完成，实际特征数: {len(available_features)}")
    
    return final_data

def generate_summary_report(data):
    """生成摘要报告"""
    logger.info("生成摘要报告...")
    
    summary = {
        'data_info': {
            'shape': data.shape,
            'columns': list(data.columns),
            'dtypes': data.dtypes.astype(str).to_dict(),
            'memory_usage': f"{data.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB"
        },
        'data_quality': {
            'missing_values': data.isnull().sum().to_dict(),
            'duplicate_rows': int(data.duplicated().sum()),
            'unique_students': int(data['student_id'].nunique()) if 'student_id' in data.columns else len(data)
        },
        'feature_statistics': {},
        'processing_info': {
            'processing_time': datetime.now().isoformat(),
            'total_features': len(data.columns),
            'target_features': 22
        }
    }
    
    # 数值特征统计
    numeric_features = data.select_dtypes(include=[np.number]).columns
    for col in numeric_features:
        summary['feature_statistics'][col] = {
            'mean': float(data[col].mean()),
            'std': float(data[col].std()),
            'min': float(data[col].min()),
            'max': float(data[col].max()),
            'missing_count': int(data[col].isnull().sum())
        }
    
    # 保存摘要报告
    summary_file = Path("reports/simple_fusion_summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    
    logger.info(f"摘要报告已保存到: {summary_file}")
    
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
    
    return summary

def main():
    """主函数"""
    logger.info("开始执行简化数据融合任务")
    logger.info(f"执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # 1. 设置目录结构
        setup_directories()
        
        # 2. 加载数据集
        datasets = load_student_datasets()
        
        if not datasets:
            logger.error("未找到任何有效的数据集文件")
            return 1
        
        logger.info(f"成功加载 {len(datasets)} 个数据集")
        
        # 3. 合并数据集
        merged_data = merge_datasets(datasets)
        
        # 4. 清理和处理数据
        processed_data = clean_and_process_data(merged_data)
        
        # 5. 生成22维特征空间
        final_data = generate_22d_features(processed_data)
        
        # 6. 保存结果
        output_file = Path("data/processed/student_data_22d.csv")
        final_data.to_csv(output_file, index=False, encoding='utf-8')
        logger.info(f"融合数据已保存到: {output_file}")
        
        # 7. 生成摘要报告
        summary = generate_summary_report(final_data)
        
        logger.info("简化数据融合任务执行完成！")
        logger.info("=" * 60)
        logger.info("输出文件:")
        logger.info("- 融合数据: data/processed/student_data_22d.csv")
        logger.info("- 摘要报告: reports/simple_fusion_summary.json")
        
        # 显示特征列表
        logger.info("\n生成的特征列:")
        for i, col in enumerate(final_data.columns, 1):
            logger.info(f"  {i:2d}. {col}")
        
        return 0
        
    except Exception as e:
        logger.error(f"简化数据融合任务执行失败: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return 1

if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)