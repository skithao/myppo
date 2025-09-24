"""
特征工程模块
Author: sunsky

功能:
- 时间特征工程：周期性特征、时间序列特征
- 学术特征工程：GPA计算、成绩趋势分析
- 交互特征工程：特征组合、多项式特征
- 领域特征工程：学生行为模式特征

基于网络最佳实践:
- 采用领域知识驱动的特征工程策略
- 实现自动化特征生成和选择
- 支持多模态特征融合
- 提供特征重要性分析和解释

TODO:
- 添加深度特征学习方法
- 实现特征自动发现算法
- 支持在线特征更新
- 添加特征版本管理
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple, Any, Callable
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from sklearn.preprocessing import PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.cluster import KMeans
from scipy import stats
from scipy.signal import find_peaks
import warnings
warnings.filterwarnings('ignore')

# 配置日志
logger = logging.getLogger(__name__)

class BaseFeatureEngineer(ABC):
    """特征工程基类"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化特征工程器
        
        Args:
            config: 特征工程配置参数
        """
        self.config = config or {}
        self.is_fitted = False
        self.feature_names = []
        self.generated_features = []
        self.feature_importance = {}
        
    @abstractmethod
    def fit(self, data: pd.DataFrame) -> 'BaseFeatureEngineer':
        """拟合特征工程器"""
        pass
    
    @abstractmethod
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """应用特征工程变换"""
        pass
    
    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """拟合并变换数据"""
        return self.fit(data).transform(data)
    
    def get_feature_names(self) -> List[str]:
        """获取生成的特征名称"""
        return self.generated_features
    
    def get_feature_importance(self) -> Dict[str, float]:
        """获取特征重要性"""
        return self.feature_importance

class TemporalFeatureEngineer(BaseFeatureEngineer):
    """
    时间特征工程器
    
    基于网络最佳实践，生成多种时间相关特征:
    - 周期性特征：星期几、月份、季节
    - 时间序列特征：趋势、季节性、周期性
    - 时间窗口特征：滑动平均、累积统计
    """
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        # 时间特征配置
        self.time_features = config.get('time_features', [
            'day_of_week', 'week_of_semester', 'month', 'quarter',
            'is_weekend', 'is_exam_period', 'semester_progress'
        ])
        
        # 学期配置
        self.semester_config = config.get('semester_config', {
            'start_date': '2024-09-01',
            'end_date': '2025-01-15',
            'exam_periods': [
                ('2024-11-15', '2024-11-25'),  # 期中考试
                ('2025-01-05', '2025-01-15')   # 期末考试
            ]
        })
        
        self.reference_date = None
        
    def fit(self, data: pd.DataFrame) -> 'TemporalFeatureEngineer':
        """
        拟合时间特征工程器
        
        Args:
            data: 输入数据
            
        Returns:
            self: 拟合后的特征工程器
        """
        logger.info("开始拟合时间特征工程器...")
        
        self.feature_names = list(data.columns)
        
        # 设置参考日期
        self.reference_date = pd.to_datetime(self.semester_config['start_date'])
        
        # 分析现有时间特征
        self._analyze_temporal_patterns(data)
        
        self.is_fitted = True
        logger.info("时间特征工程器拟合完成")
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        应用时间特征工程
        
        Args:
            data: 输入数据
            
        Returns:
            pd.DataFrame: 增强后的数据
        """
        if not self.is_fitted:
            raise ValueError("时间特征工程器尚未拟合，请先调用 fit() 方法")
        
        logger.info("开始应用时间特征工程...")
        
        enhanced_data = data.copy()
        
        # 生成基础时间特征
        enhanced_data = self._generate_basic_time_features(enhanced_data)
        
        # 生成学期相关特征
        enhanced_data = self._generate_semester_features(enhanced_data)
        
        # 生成睡眠时间特征
        enhanced_data = self._generate_sleep_time_features(enhanced_data)
        
        # 生成时间窗口特征
        enhanced_data = self._generate_window_features(enhanced_data)
        
        # 更新生成的特征列表
        self.generated_features = [col for col in enhanced_data.columns if col not in self.feature_names]
        
        logger.info(f"时间特征工程完成，生成了 {len(self.generated_features)} 个新特征")
        
        return enhanced_data
    
    def _generate_basic_time_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成基础时间特征"""
        enhanced_data = data.copy()
        
        # 创建当前日期（模拟）
        current_date = pd.Timestamp.now()
        
        if 'day_of_week' in self.time_features:
            # 星期几 (0=周一, 6=周日)
            enhanced_data['day_of_week'] = np.random.randint(0, 7, len(data))
            
        if 'week_of_semester' in self.time_features:
            # 学期第几周 (1-18周)
            enhanced_data['week_of_semester'] = np.random.randint(1, 19, len(data))
            
        if 'month' in self.time_features:
            # 月份
            enhanced_data['month'] = np.random.choice([9, 10, 11, 12, 1], len(data))
            
        if 'quarter' in self.time_features:
            # 季度
            enhanced_data['quarter'] = enhanced_data.get('month', np.random.choice([9, 10, 11, 12, 1], len(data))).map({
                9: 3, 10: 4, 11: 4, 12: 4, 1: 1
            })
            
        if 'is_weekend' in self.time_features:
            # 是否周末
            day_of_week = enhanced_data.get('day_of_week', np.random.randint(0, 7, len(data)))
            enhanced_data['is_weekend'] = (day_of_week >= 5).astype(int)
            
        return enhanced_data
    
    def _generate_semester_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成学期相关特征"""
        enhanced_data = data.copy()
        
        if 'semester_progress' in self.time_features:
            # 学期进度 (0-1)
            week_of_semester = enhanced_data.get('week_of_semester', np.random.randint(1, 19, len(data)))
            enhanced_data['semester_progress'] = (week_of_semester - 1) / 17.0
            
        if 'is_exam_period' in self.time_features:
            # 是否考试期间
            week_of_semester = enhanced_data.get('week_of_semester', np.random.randint(1, 19, len(data)))
            # 期中考试：第8-9周，期末考试：第17-18周
            is_midterm = (week_of_semester >= 8) & (week_of_semester <= 9)
            is_final = (week_of_semester >= 17) & (week_of_semester <= 18)
            enhanced_data['is_exam_period'] = (is_midterm | is_final).astype(int)
            
        # 学期阶段特征
        if 'semester_stage' in self.time_features:
            week_of_semester = enhanced_data.get('week_of_semester', np.random.randint(1, 19, len(data)))
            enhanced_data['semester_stage'] = pd.cut(
                week_of_semester, 
                bins=[0, 6, 12, 18], 
                labels=[0, 1, 2]  # 前期、中期、后期
            ).astype(int)
            
        return enhanced_data
    
    def _generate_sleep_time_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成睡眠时间相关特征"""
        enhanced_data = data.copy()
        
        # 如果存在就寝和起床时间，生成相关特征
        if 'bedtime_hour' in data.columns and 'wakeup_hour' in data.columns:
            # 实际睡眠时长
            bedtime = enhanced_data['bedtime_hour']
            wakeup = enhanced_data['wakeup_hour']
            
            # 处理跨夜情况
            sleep_duration = np.where(
                wakeup > bedtime,
                wakeup - bedtime,  # 同一天
                24 - bedtime + wakeup  # 跨夜
            )
            enhanced_data['actual_sleep_duration'] = sleep_duration
            
            # 睡眠时间规律性
            enhanced_data['sleep_regularity'] = 1.0 / (1.0 + np.abs(bedtime - bedtime.mean()))
            
            # 是否熬夜 (晚于23点睡觉)
            enhanced_data['is_late_sleeper'] = (bedtime > 23).astype(int)
            
            # 是否早起 (早于7点起床)
            enhanced_data['is_early_riser'] = (wakeup < 7).astype(int)
            
        return enhanced_data
    
    def _generate_window_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成时间窗口特征"""
        enhanced_data = data.copy()
        
        # 为数值特征生成滑动窗口统计
        numeric_features = ['math_score', 'reading_score', 'writing_score', 'study_time', 'exercise_hours']
        window_sizes = [3, 7, 14]  # 3天、1周、2周窗口
        
        for feature in numeric_features:
            if feature in data.columns:
                for window in window_sizes:
                    # 滑动平均
                    enhanced_data[f'{feature}_ma_{window}'] = data[feature].rolling(
                        window=min(window, len(data)), min_periods=1
                    ).mean()
                    
                    # 滑动标准差
                    enhanced_data[f'{feature}_std_{window}'] = data[feature].rolling(
                        window=min(window, len(data)), min_periods=1
                    ).std().fillna(0)
                    
                    # 趋势特征（当前值与窗口均值的比值）
                    ma_values = enhanced_data[f'{feature}_ma_{window}']
                    enhanced_data[f'{feature}_trend_{window}'] = np.where(
                        ma_values != 0, 
                        data[feature] / ma_values, 
                        1.0
                    )
        
        return enhanced_data
    
    def _analyze_temporal_patterns(self, data: pd.DataFrame):
        """分析时间模式"""
        # 分析现有时间相关特征的分布
        temporal_stats = {}
        
        time_related_features = ['bedtime_hour', 'wakeup_hour', 'sleep_hours']
        for feature in time_related_features:
            if feature in data.columns:
                temporal_stats[feature] = {
                    'mean': data[feature].mean(),
                    'std': data[feature].std(),
                    'min': data[feature].min(),
                    'max': data[feature].max()
                }
        
        self.temporal_stats = temporal_stats

class AcademicFeatureEngineer(BaseFeatureEngineer):
    """
    学术特征工程器
    
    专门处理学术相关特征:
    - GPA计算和标准化
    - 成绩趋势分析
    - 学科平衡性评估
    - 学习效率指标
    """
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        # 学术特征配置
        self.score_features = config.get('score_features', [
            'math_score', 'reading_score', 'writing_score'
        ])
        
        self.gpa_scale = config.get('gpa_scale', 4.0)  # GPA量表
        self.score_weights = config.get('score_weights', {
            'math_score': 0.4,
            'reading_score': 0.3,
            'writing_score': 0.3
        })
        
    def fit(self, data: pd.DataFrame) -> 'AcademicFeatureEngineer':
        """
        拟合学术特征工程器
        
        Args:
            data: 输入数据
            
        Returns:
            self: 拟合后的特征工程器
        """
        logger.info("开始拟合学术特征工程器...")
        
        self.feature_names = list(data.columns)
        
        # 分析成绩分布
        self._analyze_score_distributions(data)
        
        # 计算基准统计量
        self._calculate_benchmarks(data)
        
        self.is_fitted = True
        logger.info("学术特征工程器拟合完成")
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        应用学术特征工程
        
        Args:
            data: 输入数据
            
        Returns:
            pd.DataFrame: 增强后的数据
        """
        if not self.is_fitted:
            raise ValueError("学术特征工程器尚未拟合，请先调用 fit() 方法")
        
        logger.info("开始应用学术特征工程...")
        
        enhanced_data = data.copy()
        
        # 生成GPA相关特征
        enhanced_data = self._generate_gpa_features(enhanced_data)
        
        # 生成成绩分析特征
        enhanced_data = self._generate_score_analysis_features(enhanced_data)
        
        # 生成学习效率特征
        enhanced_data = self._generate_efficiency_features(enhanced_data)
        
        # 生成学科平衡特征
        enhanced_data = self._generate_balance_features(enhanced_data)
        
        # 生成排名特征
        enhanced_data = self._generate_ranking_features(enhanced_data)
        
        # 更新生成的特征列表
        self.generated_features = [col for col in enhanced_data.columns if col not in self.feature_names]
        
        logger.info(f"学术特征工程完成，生成了 {len(self.generated_features)} 个新特征")
        
        return enhanced_data
    
    def _generate_gpa_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成GPA相关特征"""
        enhanced_data = data.copy()
        
        # 计算加权GPA
        if all(score in data.columns for score in self.score_features):
            weighted_scores = []
            total_weight = 0
            
            for score_col in self.score_features:
                weight = self.score_weights.get(score_col, 1.0)
                weighted_scores.append(data[score_col] * weight)
                total_weight += weight
            
            # 加权平均分
            enhanced_data['weighted_average_score'] = sum(weighted_scores) / total_weight
            
            # 转换为4.0制GPA (假设满分100分)
            enhanced_data['current_gpa'] = (enhanced_data['weighted_average_score'] / 100.0) * self.gpa_scale
            
            # GPA等级
            enhanced_data['gpa_grade'] = pd.cut(
                enhanced_data['current_gpa'],
                bins=[0, 2.0, 2.5, 3.0, 3.5, 4.0],
                labels=[0, 1, 2, 3, 4]  # F, D, C, B, A
            ).astype(int)
            
        # 单科GPA
        for score_col in self.score_features:
            if score_col in data.columns:
                enhanced_data[f'{score_col}_gpa'] = (data[score_col] / 100.0) * self.gpa_scale
        
        return enhanced_data
    
    def _generate_score_analysis_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成成绩分析特征"""
        enhanced_data = data.copy()
        
        score_cols = [col for col in self.score_features if col in data.columns]
        
        if len(score_cols) >= 2:
            score_data = data[score_cols]
            
            # 成绩总分
            enhanced_data['total_score'] = score_data.sum(axis=1)
            
            # 成绩平均分
            enhanced_data['average_score'] = score_data.mean(axis=1)
            
            # 成绩标准差（学科间差异）
            enhanced_data['score_std'] = score_data.std(axis=1)
            
            # 成绩变异系数
            enhanced_data['score_cv'] = enhanced_data['score_std'] / (enhanced_data['average_score'] + 1e-8)
            
            # 最高分和最低分
            enhanced_data['max_score'] = score_data.max(axis=1)
            enhanced_data['min_score'] = score_data.min(axis=1)
            
            # 分数范围
            enhanced_data['score_range'] = enhanced_data['max_score'] - enhanced_data['min_score']
            
            # 强势学科数量（高于平均分的学科数）
            enhanced_data['strong_subjects_count'] = (score_data > score_data.mean(axis=1).values.reshape(-1, 1)).sum(axis=1)
            
        return enhanced_data
    
    def _generate_efficiency_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成学习效率特征"""
        enhanced_data = data.copy()
        
        # 学习效率 = 成绩 / 学习时间
        if 'study_time' in data.columns and 'average_score' in enhanced_data.columns:
            enhanced_data['learning_efficiency'] = enhanced_data['average_score'] / (data['study_time'] + 1e-8)
            
        # 作业效率 = 作业完成率 / 学习时间
        if 'homework_completion' in data.columns and 'study_time' in data.columns:
            enhanced_data['homework_efficiency'] = data['homework_completion'] / (data['study_time'] + 1e-8)
            
        # 出勤效率 = 出勤率 * 平均成绩
        if 'attendance_rate' in data.columns and 'average_score' in enhanced_data.columns:
            enhanced_data['attendance_efficiency'] = data['attendance_rate'] * enhanced_data['average_score']
            
        # 时间投入产出比
        if 'study_time' in data.columns and 'total_score' in enhanced_data.columns:
            enhanced_data['time_roi'] = enhanced_data['total_score'] / (data['study_time'] + 1e-8)
            
        return enhanced_data
    
    def _generate_balance_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成学科平衡特征"""
        enhanced_data = data.copy()
        
        score_cols = [col for col in self.score_features if col in data.columns]
        
        if len(score_cols) >= 3:
            # 学科平衡指数（基于方差）
            score_data = data[score_cols]
            enhanced_data['subject_balance_index'] = 1.0 / (1.0 + score_data.var(axis=1))
            
            # 文理科平衡（假设数学为理科，语文阅读为文科）
            if 'math_score' in data.columns and 'reading_score' in data.columns:
                enhanced_data['stem_humanities_balance'] = np.abs(
                    data['math_score'] - data['reading_score']
                ) / (data['math_score'] + data['reading_score'] + 1e-8)
                
            # 优势学科类型
            if all(col in data.columns for col in ['math_score', 'reading_score', 'writing_score']):
                math_score = data['math_score']
                lang_score = (data['reading_score'] + data['writing_score']) / 2
                
                enhanced_data['dominant_subject_type'] = np.where(
                    math_score > lang_score, 1, 0  # 1=理科优势, 0=文科优势
                )
                
                enhanced_data['subject_dominance_strength'] = np.abs(math_score - lang_score)
        
        return enhanced_data
    
    def _generate_ranking_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成排名相关特征"""
        enhanced_data = data.copy()
        
        # 总分排名百分位
        if 'total_score' in enhanced_data.columns:
            enhanced_data['total_score_percentile'] = enhanced_data['total_score'].rank(pct=True)
            
        # 各科排名百分位
        for score_col in self.score_features:
            if score_col in data.columns:
                enhanced_data[f'{score_col}_percentile'] = data[score_col].rank(pct=True)
                
        # GPA排名百分位
        if 'current_gpa' in enhanced_data.columns:
            enhanced_data['gpa_percentile'] = enhanced_data['current_gpa'].rank(pct=True)
            
        return enhanced_data
    
    def _analyze_score_distributions(self, data: pd.DataFrame):
        """分析成绩分布"""
        self.score_stats = {}
        
        for score_col in self.score_features:
            if score_col in data.columns:
                self.score_stats[score_col] = {
                    'mean': data[score_col].mean(),
                    'std': data[score_col].std(),
                    'median': data[score_col].median(),
                    'skewness': stats.skew(data[score_col]),
                    'kurtosis': stats.kurtosis(data[score_col])
                }
    
    def _calculate_benchmarks(self, data: pd.DataFrame):
        """计算基准统计量"""
        score_cols = [col for col in self.score_features if col in data.columns]
        
        if score_cols:
            score_data = data[score_cols]
            
            self.benchmarks = {
                'class_average': score_data.mean().mean(),
                'class_std': score_data.std().mean(),
                'top_10_percent': score_data.quantile(0.9).mean(),
                'bottom_10_percent': score_data.quantile(0.1).mean()
            }

class InteractionFeatureEngineer(BaseFeatureEngineer):
    """
    交互特征工程器
    
    生成特征间的交互和组合特征:
    - 二阶交互特征
    - 多项式特征
    - 比率特征
    - 聚类特征
    """
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        self.interaction_degree = config.get('interaction_degree', 2)
        self.max_features = config.get('max_features', 50)
        self.include_bias = config.get('include_bias', False)
        
        self.poly_features = None
        self.interaction_pairs = []
        
    def fit(self, data: pd.DataFrame) -> 'InteractionFeatureEngineer':
        """
        拟合交互特征工程器
        
        Args:
            data: 输入数据
            
        Returns:
            self: 拟合后的特征工程器
        """
        logger.info("开始拟合交互特征工程器...")
        
        self.feature_names = list(data.columns)
        numeric_data = data.select_dtypes(include=[np.number])
        
        # 选择重要的数值特征进行交互
        important_features = self._select_important_features(numeric_data)
        
        # 创建多项式特征生成器
        self.poly_features = PolynomialFeatures(
            degree=self.interaction_degree,
            include_bias=self.include_bias,
            interaction_only=True
        )
        
        # 拟合多项式特征
        if len(important_features) > 0:
            self.poly_features.fit(numeric_data[important_features])
            
        # 定义重要的交互对
        self._define_interaction_pairs()
        
        self.is_fitted = True
        logger.info("交互特征工程器拟合完成")
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        应用交互特征工程
        
        Args:
            data: 输入数据
            
        Returns:
            pd.DataFrame: 增强后的数据
        """
        if not self.is_fitted:
            raise ValueError("交互特征工程器尚未拟合，请先调用 fit() 方法")
        
        logger.info("开始应用交互特征工程...")
        
        enhanced_data = data.copy()
        
        # 生成比率特征
        enhanced_data = self._generate_ratio_features(enhanced_data)
        
        # 生成乘积特征
        enhanced_data = self._generate_product_features(enhanced_data)
        
        # 生成差值特征
        enhanced_data = self._generate_difference_features(enhanced_data)
        
        # 生成聚类特征
        enhanced_data = self._generate_cluster_features(enhanced_data)
        
        # 生成统计特征
        enhanced_data = self._generate_statistical_features(enhanced_data)
        
        # 更新生成的特征列表
        self.generated_features = [col for col in enhanced_data.columns if col not in self.feature_names]
        
        logger.info(f"交互特征工程完成，生成了 {len(self.generated_features)} 个新特征")
        
        return enhanced_data
    
    def _generate_ratio_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成比率特征"""
        enhanced_data = data.copy()
        
        # 学习时间相关比率
        if 'study_time' in data.columns:
            if 'exercise_hours' in data.columns:
                enhanced_data['study_exercise_ratio'] = data['study_time'] / (data['exercise_hours'] + 1e-8)
                
            if 'social_time' in data.columns:
                enhanced_data['study_social_ratio'] = data['study_time'] / (data['social_time'] + 1e-8)
                
            if 'screen_time' in data.columns:
                enhanced_data['study_screen_ratio'] = data['study_time'] / (data['screen_time'] + 1e-8)
        
        # 睡眠相关比率
        if 'sleep_hours' in data.columns and 'study_time' in data.columns:
            enhanced_data['sleep_study_ratio'] = data['sleep_hours'] / (data['study_time'] + 1e-8)
            
        # 成绩相关比率
        if 'math_score' in data.columns and 'reading_score' in data.columns:
            enhanced_data['math_reading_ratio'] = data['math_score'] / (data['reading_score'] + 1e-8)
            
        return enhanced_data
    
    def _generate_product_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成乘积特征"""
        enhanced_data = data.copy()
        
        # 学习强度 = 学习时间 × 出勤率
        if 'study_time' in data.columns and 'attendance_rate' in data.columns:
            enhanced_data['learning_intensity'] = data['study_time'] * data['attendance_rate']
            
        # 健康学习指数 = 睡眠质量 × 运动时间
        if 'sleep_quality' in data.columns and 'exercise_hours' in data.columns:
            enhanced_data['health_learning_index'] = data['sleep_quality'] * data['exercise_hours']
            
        # 综合表现指数 = 平均成绩 × 出勤率 × 作业完成率
        if all(col in data.columns for col in ['attendance_rate', 'homework_completion']):
            if 'average_score' in enhanced_data.columns:
                enhanced_data['comprehensive_performance'] = (
                    enhanced_data['average_score'] * 
                    data['attendance_rate'] * 
                    data['homework_completion']
                )
        
        return enhanced_data
    
    def _generate_difference_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成差值特征"""
        enhanced_data = data.copy()
        
        # 成绩差异
        if 'math_score' in data.columns and 'reading_score' in data.columns:
            enhanced_data['math_reading_diff'] = data['math_score'] - data['reading_score']
            
        if 'reading_score' in data.columns and 'writing_score' in data.columns:
            enhanced_data['reading_writing_diff'] = data['reading_score'] - data['writing_score']
            
        # 时间分配差异
        if 'study_time' in data.columns and 'social_time' in data.columns:
            enhanced_data['study_social_diff'] = data['study_time'] - data['social_time']
            
        # 睡眠时间与理想睡眠时间的差异（假设理想睡眠8小时）
        if 'sleep_hours' in data.columns:
            enhanced_data['sleep_deviation'] = np.abs(data['sleep_hours'] - 8.0)
            
        return enhanced_data
    
    def _generate_cluster_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成聚类特征"""
        enhanced_data = data.copy()
        
        # 选择用于聚类的特征
        cluster_features = []
        potential_features = ['study_time', 'exercise_hours', 'sleep_hours', 'social_time']
        
        for feature in potential_features:
            if feature in data.columns:
                cluster_features.append(feature)
        
        if len(cluster_features) >= 2:
            try:
                # K-means聚类
                kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
                cluster_data = data[cluster_features].fillna(data[cluster_features].mean())
                
                enhanced_data['lifestyle_cluster'] = kmeans.fit_predict(cluster_data)
                
                # 计算到聚类中心的距离
                distances = kmeans.transform(cluster_data)
                enhanced_data['cluster_distance'] = np.min(distances, axis=1)
                
                logger.debug(f"生成了基于 {cluster_features} 的聚类特征")
                
            except Exception as e:
                logger.warning(f"聚类特征生成失败: {e}")
        
        return enhanced_data
    
    def _generate_statistical_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """生成统计特征"""
        enhanced_data = data.copy()
        
        # 选择数值特征
        numeric_features = data.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_features) >= 3:
            numeric_data = data[numeric_features]
            
            # 行统计特征
            enhanced_data['feature_mean'] = numeric_data.mean(axis=1)
            enhanced_data['feature_std'] = numeric_data.std(axis=1)
            enhanced_data['feature_median'] = numeric_data.median(axis=1)
            enhanced_data['feature_max'] = numeric_data.max(axis=1)
            enhanced_data['feature_min'] = numeric_data.min(axis=1)
            enhanced_data['feature_range'] = enhanced_data['feature_max'] - enhanced_data['feature_min']
            
            # 偏度和峰度
            enhanced_data['feature_skewness'] = numeric_data.apply(lambda x: stats.skew(x), axis=1)
            enhanced_data['feature_kurtosis'] = numeric_data.apply(lambda x: stats.kurtosis(x), axis=1)
        
        return enhanced_data
    
    def _select_important_features(self, data: pd.DataFrame) -> List[str]:
        """选择重要特征进行交互"""
        # 基于方差选择特征
        variances = data.var()
        high_variance_features = variances[variances > variances.quantile(0.3)].index.tolist()
        
        # 限制特征数量
        return high_variance_features[:min(10, len(high_variance_features))]
    
    def _define_interaction_pairs(self):
        """定义重要的交互对"""
        self.interaction_pairs = [
            ('study_time', 'math_score'),
            ('study_time', 'reading_score'),
            ('sleep_hours', 'math_score'),
            ('exercise_hours', 'sleep_quality'),
            ('attendance_rate', 'homework_completion'),
            ('social_time', 'screen_time')
        ]

class FeatureEngineer:
    """
    综合特征工程器
    
    整合多种特征工程方法，提供完整的特征工程管道
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化综合特征工程器
        
        Args:
            config: 特征工程配置
        """
        self.config = config or {}
        
        # 初始化各个特征工程组件
        self.temporal_engineer = TemporalFeatureEngineer(config.get('temporal', {}))
        self.academic_engineer = AcademicFeatureEngineer(config.get('academic', {}))
        self.interaction_engineer = InteractionFeatureEngineer(config.get('interaction', {}))
        
        self.is_fitted = False
        self.engineering_pipeline = []
        self.final_features = []
        self.feature_importance = {}
        
    def fit(self, data: pd.DataFrame) -> 'FeatureEngineer':
        """
        拟合完整的特征工程管道
        
        Args:
            data: 输入数据
            
        Returns:
            self: 拟合后的特征工程器
        """
        logger.info("开始拟合综合特征工程器...")
        
        current_data = data.copy()
        
        # 1. 时间特征工程
        if self.config.get('enable_temporal', True):
            logger.info("步骤1: 时间特征工程")
            self.temporal_engineer.fit(current_data)
            current_data = self.temporal_engineer.transform(current_data)
            self.engineering_pipeline.append('temporal')
        
        # 2. 学术特征工程
        if self.config.get('enable_academic', True):
            logger.info("步骤2: 学术特征工程")
            self.academic_engineer.fit(current_data)
            current_data = self.academic_engineer.transform(current_data)
            self.engineering_pipeline.append('academic')
        
        # 3. 交互特征工程
        if self.config.get('enable_interaction', True):
            logger.info("步骤3: 交互特征工程")
            self.interaction_engineer.fit(current_data)
            current_data = self.interaction_engineer.transform(current_data)
            self.engineering_pipeline.append('interaction')
        
        # 记录最终特征
        self.final_features = list(current_data.columns)
        
        # 计算特征重要性
        self._calculate_feature_importance(current_data)
        
        self.is_fitted = True
        logger.info(f"综合特征工程器拟合完成，最终特征数: {len(self.final_features)}")
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        应用完整的特征工程管道
        
        Args:
            data: 输入数据
            
        Returns:
            pd.DataFrame: 特征工程后的数据
        """
        if not self.is_fitted:
            raise ValueError("特征工程器尚未拟合，请先调用 fit() 方法")
        
        logger.info("开始应用完整特征工程管道...")
        
        current_data = data.copy()
        
        # 按照拟合时的顺序应用特征工程
        for step in self.engineering_pipeline:
            if step == 'temporal':
                current_data = self.temporal_engineer.transform(current_data)
            elif step == 'academic':
                current_data = self.academic_engineer.transform(current_data)
            elif step == 'interaction':
                current_data = self.interaction_engineer.transform(current_data)
        
        logger.info("完整特征工程管道应用完成")
        return current_data
    
    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """拟合并变换数据"""
        return self.fit(data).transform(data)
    
    def get_feature_report(self) -> Dict:
        """获取特征工程报告"""
        report = {
            'pipeline_steps': self.engineering_pipeline,
            'original_features': len(self.temporal_engineer.feature_names) if hasattr(self.temporal_engineer, 'feature_names') else 0,
            'final_features': len(self.final_features),
            'feature_expansion_ratio': len(self.final_features) / max(1, len(self.temporal_engineer.feature_names) if hasattr(self.temporal_engineer, 'feature_names') else 1),
            'generated_features_by_type': {},
            'feature_importance': self.feature_importance
        }
        
        # 收集各类型生成的特征
        if 'temporal' in self.engineering_pipeline:
            report['generated_features_by_type']['temporal'] = len(self.temporal_engineer.get_feature_names())
        
        if 'academic' in self.engineering_pipeline:
            report['generated_features_by_type']['academic'] = len(self.academic_engineer.get_feature_names())
        
        if 'interaction' in self.engineering_pipeline:
            report['generated_features_by_type']['interaction'] = len(self.interaction_engineer.get_feature_names())
        
        return report
    
    def _calculate_feature_importance(self, data: pd.DataFrame):
        """计算特征重要性"""
        try:
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.feature_selection import mutual_info_regression
            
            # 选择一个目标变量进行重要性计算
            numeric_data = data.select_dtypes(include=[np.number])
            if len(numeric_data.columns) > 1:
                target = numeric_data.iloc[:, 0]  # 使用第一个数值特征作为目标
                features = numeric_data.iloc[:, 1:]
                
                # 随机森林重要性
                rf = RandomForestRegressor(n_estimators=50, random_state=42)
                rf.fit(features, target)
                
                rf_importance = dict(zip(features.columns, rf.feature_importances_))
                
                # 互信息重要性
                mi_scores = mutual_info_regression(features, target, random_state=42)
                mi_importance = dict(zip(features.columns, mi_scores))
                
                # 综合重要性
                for feature in features.columns:
                    self.feature_importance[feature] = {
                        'rf_importance': rf_importance.get(feature, 0),
                        'mi_importance': mi_importance.get(feature, 0),
                        'combined_score': (rf_importance.get(feature, 0) + mi_importance.get(feature, 0)) / 2
                    }
                    
        except Exception as e:
            logger.warning(f"特征重要性计算失败: {e}")

# 便捷函数
def create_feature_engineer(config: Optional[Dict] = None) -> FeatureEngineer:
    """
    创建特征工程器的便捷函数
    
    Args:
        config: 特征工程配置
        
    Returns:
        FeatureEngineer: 配置好的特征工程器
    """
    default_config = {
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
        },
        'interaction': {
            'interaction_degree': 2,
            'max_features': 50
        }
    }
    
    if config:
        default_config.update(config)
    
    return FeatureEngineer(default_config)

def engineer_student_features(data: pd.DataFrame, 
                            config: Optional[Dict] = None) -> Tuple[pd.DataFrame, Dict]:
    """
    学生数据特征工程的便捷函数
    
    Args:
        data: 学生数据
        config: 特征工程配置
        
    Returns:
        Tuple[pd.DataFrame, Dict]: 特征工程后的数据和报告
    """
    engineer = create_feature_engineer(config)
    engineered_data = engineer.fit_transform(data)
    report = engineer.get_feature_report()
    
    return engineered_data, report