"""
数据预处理器模块
Author: sunsky

功能:
- 分层标准化处理多源异构数据
- 智能特征选择和缺失值处理
- 数据质量评估和异常检测
- 支持多种数据格式和编码方式

基于网络最佳实践:
- 采用分层标准化策略处理不同类型特征
- 使用鲁棒性方法处理异常值和噪声
- 实现自适应特征选择算法
- 支持多模态数据融合预处理

TODO:
- 添加更多数据增强方法
- 实现在线学习的增量预处理
- 支持联邦学习场景下的隐私保护预处理
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple, Any
import logging
from abc import ABC, abstractmethod
from sklearn.preprocessing import (
    StandardScaler, RobustScaler, MinMaxScaler, 
    PowerTransformer, LabelEncoder, OneHotEncoder
)
from sklearn.feature_selection import (
    SelectKBest, f_regression, mutual_info_regression,
    RFE, SelectFromModel
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
import warnings
warnings.filterwarnings('ignore')

# 配置日志
logger = logging.getLogger(__name__)

class BasePreprocessor(ABC):
    """数据预处理器基类"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化预处理器
        
        Args:
            config: 预处理配置参数
        """
        self.config = config or {}
        self.is_fitted = False
        self.feature_names = []
        self.preprocessing_stats = {}
        
    @abstractmethod
    def fit(self, data: pd.DataFrame) -> 'BasePreprocessor':
        """拟合预处理器"""
        pass
    
    @abstractmethod
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """应用预处理变换"""
        pass
    
    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """拟合并变换数据"""
        return self.fit(data).transform(data)
    
    def get_feature_names(self) -> List[str]:
        """获取特征名称"""
        return self.feature_names
    
    def get_stats(self) -> Dict:
        """获取预处理统计信息"""
        return self.preprocessing_stats

class LayeredNormalizer(BasePreprocessor):
    """
    分层标准化器
    
    基于网络最佳实践，对不同类型的特征采用不同的标准化策略:
    - 学术特征: StandardScaler (正态分布假设)
    - 生活方式特征: RobustScaler (抗异常值)
    - 健康特征: MinMaxScaler (保持分布形状)
    - 时间特征: PowerTransformer (处理偏态分布)
    """
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        # 特征分组定义
        self.feature_groups = {
            'academic': [
                'math_score', 'reading_score', 'writing_score', 
                'attendance_rate', 'homework_completion'
            ],
            'lifestyle': [
                'study_time', 'social_time', 'exercise_hours', 'screen_time'
            ],
            'health': [
                'sleep_hours', 'sleep_quality', 'health_status', 'medical_visits'
            ],
            'temporal': [
                'bedtime_hour', 'wakeup_hour', 'day_of_week', 'week_of_semester'
            ],
            'social': [
                'parental_education', 'lunch_type'
            ]
        }
        
        # 初始化标准化器
        self.scalers = {
            'academic': StandardScaler(),
            'lifestyle': RobustScaler(quantile_range=(25.0, 75.0)),
            'health': MinMaxScaler(feature_range=(0, 1)),
            'temporal': PowerTransformer(method='yeo-johnson'),
            'social': None  # 分类特征不需要标准化
        }
        
        # 分类特征编码器
        self.encoders = {}
        
    def fit(self, data: pd.DataFrame) -> 'LayeredNormalizer':
        """
        拟合分层标准化器
        
        Args:
            data: 输入数据
            
        Returns:
            self: 拟合后的标准化器
        """
        logger.info("开始拟合分层标准化器...")
        
        self.feature_names = list(data.columns)
        
        # 分层拟合标准化器
        for group_name, features in self.feature_groups.items():
            available_features = [f for f in features if f in data.columns]
            
            if not available_features:
                continue
                
            if group_name == 'social':
                # 处理分类特征
                for feature in available_features:
                    if data[feature].dtype == 'object' or data[feature].nunique() < 10:
                        encoder = LabelEncoder()
                        encoder.fit(data[feature].astype(str))
                        self.encoders[feature] = encoder
                        logger.debug(f"为特征 {feature} 拟合标签编码器")
            else:
                # 处理数值特征
                scaler = self.scalers[group_name]
                if scaler is not None:
                    try:
                        scaler.fit(data[available_features])
                        logger.debug(f"为 {group_name} 组特征拟合 {type(scaler).__name__}")
                    except Exception as e:
                        logger.warning(f"拟合 {group_name} 组标准化器失败: {e}")
        
        # 计算预处理统计信息
        self._calculate_stats(data)
        
        self.is_fitted = True
        logger.info("分层标准化器拟合完成")
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        应用分层标准化变换
        
        Args:
            data: 输入数据
            
        Returns:
            pd.DataFrame: 标准化后的数据
        """
        if not self.is_fitted:
            raise ValueError("标准化器尚未拟合，请先调用 fit() 方法")
        
        logger.info("开始应用分层标准化变换...")
        
        transformed_data = data.copy()
        
        # 分层应用标准化
        for group_name, features in self.feature_groups.items():
            available_features = [f for f in features if f in data.columns]
            
            if not available_features:
                continue
                
            if group_name == 'social':
                # 处理分类特征
                for feature in available_features:
                    if feature in self.encoders:
                        try:
                            transformed_data[feature] = self.encoders[feature].transform(
                                data[feature].astype(str)
                            )
                        except Exception as e:
                            logger.warning(f"编码特征 {feature} 失败: {e}")
            else:
                # 处理数值特征
                scaler = self.scalers[group_name]
                if scaler is not None:
                    try:
                        transformed_data[available_features] = scaler.transform(
                            data[available_features]
                        )
                        logger.debug(f"应用 {group_name} 组标准化变换")
                    except Exception as e:
                        logger.warning(f"变换 {group_name} 组特征失败: {e}")
        
        logger.info("分层标准化变换完成")
        return transformed_data
    
    def _calculate_stats(self, data: pd.DataFrame):
        """计算预处理统计信息"""
        self.preprocessing_stats = {
            'total_features': len(data.columns),
            'feature_groups': {},
            'data_quality': {
                'missing_rate': data.isnull().sum().sum() / data.size,
                'duplicate_rate': data.duplicated().sum() / len(data),
                'numeric_features': len(data.select_dtypes(include=[np.number]).columns),
                'categorical_features': len(data.select_dtypes(include=['object']).columns)
            }
        }
        
        # 各组特征统计
        for group_name, features in self.feature_groups.items():
            available_features = [f for f in features if f in data.columns]
            if available_features:
                group_data = data[available_features]
                self.preprocessing_stats['feature_groups'][group_name] = {
                    'feature_count': len(available_features),
                    'missing_rate': group_data.isnull().sum().sum() / group_data.size,
                    'mean_std': group_data.select_dtypes(include=[np.number]).std().mean() if len(group_data.select_dtypes(include=[np.number]).columns) > 0 else 0
                }

class IntelligentFeatureSelector(BasePreprocessor):
    """
    智能特征选择器
    
    基于多种特征选择方法的组合:
    - 统计方法: 方差过滤、相关性分析
    - 信息论方法: 互信息、卡方检验
    - 模型方法: 递归特征消除、基于重要性选择
    """
    
    def __init__(self, 
                 target_features: int = 22,
                 selection_methods: List[str] = None,
                 config: Optional[Dict] = None):
        """
        初始化特征选择器
        
        Args:
            target_features: 目标特征数量
            selection_methods: 特征选择方法列表
            config: 配置参数
        """
        super().__init__(config)
        
        self.target_features = target_features
        self.selection_methods = selection_methods or [
            'variance', 'correlation', 'mutual_info', 'rfe', 'model_based'
        ]
        
        # 初始化选择器
        self.selectors = {}
        self.selected_features = []
        self.feature_scores = {}
        
    def fit(self, data: pd.DataFrame, target: Optional[pd.Series] = None) -> 'IntelligentFeatureSelector':
        """
        拟合特征选择器
        
        Args:
            data: 输入数据
            target: 目标变量（可选）
            
        Returns:
            self: 拟合后的选择器
        """
        logger.info("开始拟合智能特征选择器...")
        
        self.feature_names = list(data.columns)
        numeric_data = data.select_dtypes(include=[np.number])
        
        # 如果没有目标变量，使用第一个数值特征作为代理目标
        if target is None and len(numeric_data.columns) > 0:
            target = numeric_data.iloc[:, 0]
            logger.info(f"使用 {target.name} 作为代理目标变量")
        
        feature_scores_list = []
        
        # 1. 方差过滤
        if 'variance' in self.selection_methods:
            variance_scores = self._variance_selection(numeric_data)
            feature_scores_list.append(variance_scores)
        
        # 2. 相关性分析
        if 'correlation' in self.selection_methods and target is not None:
            correlation_scores = self._correlation_selection(numeric_data, target)
            feature_scores_list.append(correlation_scores)
        
        # 3. 互信息选择
        if 'mutual_info' in self.selection_methods and target is not None:
            mi_scores = self._mutual_info_selection(numeric_data, target)
            feature_scores_list.append(mi_scores)
        
        # 4. 递归特征消除
        if 'rfe' in self.selection_methods and target is not None:
            rfe_scores = self._rfe_selection(numeric_data, target)
            feature_scores_list.append(rfe_scores)
        
        # 5. 基于模型的选择
        if 'model_based' in self.selection_methods and target is not None:
            model_scores = self._model_based_selection(numeric_data, target)
            feature_scores_list.append(model_scores)
        
        # 综合评分
        self.feature_scores = self._combine_scores(feature_scores_list)
        
        # 选择top-k特征
        self.selected_features = self._select_top_features()
        
        # 计算统计信息
        self._calculate_selection_stats(data)
        
        self.is_fitted = True
        logger.info(f"特征选择完成，选择了 {len(self.selected_features)} 个特征")
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        应用特征选择
        
        Args:
            data: 输入数据
            
        Returns:
            pd.DataFrame: 选择后的特征数据
        """
        if not self.is_fitted:
            raise ValueError("特征选择器尚未拟合，请先调用 fit() 方法")
        
        # 确保选择的特征在数据中存在
        available_features = [f for f in self.selected_features if f in data.columns]
        
        if len(available_features) < len(self.selected_features):
            logger.warning(f"部分选择的特征不存在，实际使用 {len(available_features)} 个特征")
        
        return data[available_features]
    
    def _variance_selection(self, data: pd.DataFrame) -> Dict[str, float]:
        """基于方差的特征选择"""
        variances = data.var()
        # 标准化方差分数
        variance_scores = (variances - variances.min()) / (variances.max() - variances.min() + 1e-8)
        return variance_scores.to_dict()
    
    def _correlation_selection(self, data: pd.DataFrame, target: pd.Series) -> Dict[str, float]:
        """基于相关性的特征选择"""
        correlations = data.corrwith(target).abs()
        correlations = correlations.fillna(0)
        return correlations.to_dict()
    
    def _mutual_info_selection(self, data: pd.DataFrame, target: pd.Series) -> Dict[str, float]:
        """基于互信息的特征选择"""
        try:
            mi_scores = mutual_info_regression(data, target, random_state=42)
            # 标准化互信息分数
            mi_scores = (mi_scores - mi_scores.min()) / (mi_scores.max() - mi_scores.min() + 1e-8)
            return dict(zip(data.columns, mi_scores))
        except Exception as e:
            logger.warning(f"互信息计算失败: {e}")
            return {col: 0.0 for col in data.columns}
    
    def _rfe_selection(self, data: pd.DataFrame, target: pd.Series) -> Dict[str, float]:
        """递归特征消除"""
        try:
            estimator = RandomForestRegressor(n_estimators=50, random_state=42)
            n_features = min(self.target_features, len(data.columns))
            rfe = RFE(estimator, n_features_to_select=n_features)
            rfe.fit(data, target)
            
            # 将排名转换为分数（排名越小分数越高）
            max_rank = max(rfe.ranking_)
            rfe_scores = [(max_rank - rank + 1) / max_rank for rank in rfe.ranking_]
            return dict(zip(data.columns, rfe_scores))
        except Exception as e:
            logger.warning(f"RFE选择失败: {e}")
            return {col: 0.0 for col in data.columns}
    
    def _model_based_selection(self, data: pd.DataFrame, target: pd.Series) -> Dict[str, float]:
        """基于模型重要性的特征选择"""
        try:
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(data, target)
            
            importances = rf.feature_importances_
            # 标准化重要性分数
            importances = (importances - importances.min()) / (importances.max() - importances.min() + 1e-8)
            return dict(zip(data.columns, importances))
        except Exception as e:
            logger.warning(f"模型重要性计算失败: {e}")
            return {col: 0.0 for col in data.columns}
    
    def _combine_scores(self, score_lists: List[Dict[str, float]]) -> Dict[str, float]:
        """综合多种评分方法"""
        if not score_lists:
            return {}
        
        # 获取所有特征
        all_features = set()
        for scores in score_lists:
            all_features.update(scores.keys())
        
        # 计算加权平均分数
        combined_scores = {}
        for feature in all_features:
            scores = [score_dict.get(feature, 0.0) for score_dict in score_lists]
            combined_scores[feature] = np.mean(scores)
        
        return combined_scores
    
    def _select_top_features(self) -> List[str]:
        """选择top-k特征"""
        sorted_features = sorted(
            self.feature_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return [feature for feature, score in sorted_features[:self.target_features]]
    
    def _calculate_selection_stats(self, data: pd.DataFrame):
        """计算特征选择统计信息"""
        self.preprocessing_stats = {
            'original_features': len(data.columns),
            'selected_features': len(self.selected_features),
            'selection_ratio': len(self.selected_features) / len(data.columns),
            'top_features': dict(list(sorted(
                self.feature_scores.items(), 
                key=lambda x: x[1], 
                reverse=True
            )[:10])),
            'selection_methods_used': self.selection_methods
        }

class AdvancedImputer(BasePreprocessor):
    """
    高级缺失值处理器
    
    支持多种插补策略:
    - 简单插补: 均值、中位数、众数
    - KNN插补: 基于相似样本的插补
    - 迭代插补: 基于其他特征预测缺失值
    - 智能插补: 根据数据特征自动选择最佳策略
    """
    
    def __init__(self, 
                 strategy: str = 'auto',
                 config: Optional[Dict] = None):
        """
        初始化缺失值处理器
        
        Args:
            strategy: 插补策略 ('simple', 'knn', 'iterative', 'auto')
            config: 配置参数
        """
        super().__init__(config)
        
        self.strategy = strategy
        self.imputers = {}
        self.missing_patterns = {}
        
    def fit(self, data: pd.DataFrame) -> 'AdvancedImputer':
        """
        拟合缺失值处理器
        
        Args:
            data: 输入数据
            
        Returns:
            self: 拟合后的处理器
        """
        logger.info("开始拟合高级缺失值处理器...")
        
        self.feature_names = list(data.columns)
        
        # 分析缺失模式
        self._analyze_missing_patterns(data)
        
        # 根据策略选择插补方法
        if self.strategy == 'auto':
            self._auto_select_imputers(data)
        else:
            self._create_single_imputer(data)
        
        # 拟合插补器
        for column, imputer in self.imputers.items():
            if column in data.columns and data[column].isnull().any():
                try:
                    if hasattr(imputer, 'fit'):
                        if isinstance(imputer, KNNImputer):
                            # KNN插补需要所有数值特征
                            numeric_data = data.select_dtypes(include=[np.number])
                            imputer.fit(numeric_data)
                        else:
                            imputer.fit(data[[column]])
                    logger.debug(f"为特征 {column} 拟合插补器")
                except Exception as e:
                    logger.warning(f"拟合特征 {column} 的插补器失败: {e}")
        
        self._calculate_imputation_stats(data)
        
        self.is_fitted = True
        logger.info("高级缺失值处理器拟合完成")
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        应用缺失值插补
        
        Args:
            data: 输入数据
            
        Returns:
            pd.DataFrame: 插补后的数据
        """
        if not self.is_fitted:
            raise ValueError("插补器尚未拟合，请先调用 fit() 方法")
        
        logger.info("开始应用缺失值插补...")
        
        imputed_data = data.copy()
        
        for column, imputer in self.imputers.items():
            if column in data.columns and data[column].isnull().any():
                try:
                    if isinstance(imputer, KNNImputer):
                        # KNN插补
                        numeric_data = data.select_dtypes(include=[np.number])
                        numeric_columns = list(numeric_data.columns)
                        imputed_numeric = imputer.transform(numeric_data)
                        
                        # 只更新目标列
                        if column in numeric_columns:
                            col_idx = numeric_columns.index(column)
                            imputed_data[column] = imputed_numeric[:, col_idx]
                    elif hasattr(imputer, 'transform'):
                        # 其他sklearn插补器
                        imputed_values = imputer.transform(data[[column]])
                        imputed_data[column] = imputed_values[:, 0]
                    else:
                        # 简单值插补
                        imputed_data[column] = data[column].fillna(imputer)
                    
                    logger.debug(f"完成特征 {column} 的插补")
                except Exception as e:
                    logger.warning(f"插补特征 {column} 失败: {e}")
        
        logger.info("缺失值插补完成")
        return imputed_data
    
    def _analyze_missing_patterns(self, data: pd.DataFrame):
        """分析缺失模式"""
        missing_info = {}
        
        for column in data.columns:
            missing_count = data[column].isnull().sum()
            missing_rate = missing_count / len(data)
            
            missing_info[column] = {
                'missing_count': missing_count,
                'missing_rate': missing_rate,
                'dtype': str(data[column].dtype),
                'unique_values': data[column].nunique()
            }
        
        self.missing_patterns = missing_info
    
    def _auto_select_imputers(self, data: pd.DataFrame):
        """自动选择最佳插补策略"""
        for column in data.columns:
            if not data[column].isnull().any():
                continue
                
            missing_rate = self.missing_patterns[column]['missing_rate']
            dtype = data[column].dtype
            unique_values = self.missing_patterns[column]['unique_values']
            
            # 根据数据特征选择插补策略
            if missing_rate > 0.5:
                # 缺失率过高，使用简单插补
                if np.issubdtype(dtype, np.number):
                    self.imputers[column] = SimpleImputer(strategy='median')
                else:
                    self.imputers[column] = SimpleImputer(strategy='most_frequent')
            elif missing_rate > 0.1:
                # 中等缺失率，使用KNN插补
                if np.issubdtype(dtype, np.number):
                    self.imputers[column] = KNNImputer(n_neighbors=5)
                else:
                    self.imputers[column] = SimpleImputer(strategy='most_frequent')
            else:
                # 低缺失率，使用均值/众数插补
                if np.issubdtype(dtype, np.number):
                    self.imputers[column] = SimpleImputer(strategy='mean')
                else:
                    self.imputers[column] = SimpleImputer(strategy='most_frequent')
    
    def _create_single_imputer(self, data: pd.DataFrame):
        """创建单一策略的插补器"""
        for column in data.columns:
            if not data[column].isnull().any():
                continue
                
            if self.strategy == 'simple':
                if np.issubdtype(data[column].dtype, np.number):
                    self.imputers[column] = SimpleImputer(strategy='mean')
                else:
                    self.imputers[column] = SimpleImputer(strategy='most_frequent')
            elif self.strategy == 'knn':
                if np.issubdtype(data[column].dtype, np.number):
                    self.imputers[column] = KNNImputer(n_neighbors=5)
                else:
                    self.imputers[column] = SimpleImputer(strategy='most_frequent')
    
    def _calculate_imputation_stats(self, data: pd.DataFrame):
        """计算插补统计信息"""
        total_missing = data.isnull().sum().sum()
        total_values = data.size
        
        self.preprocessing_stats = {
            'total_missing_values': int(total_missing),
            'missing_rate': total_missing / total_values,
            'columns_with_missing': len([col for col in data.columns if data[col].isnull().any()]),
            'imputation_strategies': {col: type(imp).__name__ for col, imp in self.imputers.items()},
            'missing_patterns': self.missing_patterns
        }

class OutlierDetector(BasePreprocessor):
    """
    异常值检测器
    
    支持多种异常检测方法:
    - 统计方法: IQR、Z-score
    - 聚类方法: DBSCAN
    - 机器学习方法: Isolation Forest
    """
    
    def __init__(self, 
                 method: str = 'iqr',
                 action: str = 'clip',
                 config: Optional[Dict] = None):
        """
        初始化异常值检测器
        
        Args:
            method: 检测方法 ('iqr', 'zscore', 'dbscan', 'isolation')
            action: 处理动作 ('remove', 'clip', 'transform')
            config: 配置参数
        """
        super().__init__(config)
        
        self.method = method
        self.action = action
        self.outlier_bounds = {}
        self.outlier_indices = set()
        
    def fit(self, data: pd.DataFrame) -> 'OutlierDetector':
        """
        拟合异常值检测器
        
        Args:
            data: 输入数据
            
        Returns:
            self: 拟合后的检测器
        """
        logger.info(f"开始拟合异常值检测器 (方法: {self.method})...")
        
        self.feature_names = list(data.columns)
        numeric_data = data.select_dtypes(include=[np.number])
        
        if self.method == 'iqr':
            self._fit_iqr_detector(numeric_data)
        elif self.method == 'zscore':
            self._fit_zscore_detector(numeric_data)
        elif self.method == 'dbscan':
            self._fit_dbscan_detector(numeric_data)
        
        self._calculate_outlier_stats(data)
        
        self.is_fitted = True
        logger.info("异常值检测器拟合完成")
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        应用异常值处理
        
        Args:
            data: 输入数据
            
        Returns:
            pd.DataFrame: 处理后的数据
        """
        if not self.is_fitted:
            raise ValueError("异常值检测器尚未拟合，请先调用 fit() 方法")
        
        logger.info("开始应用异常值处理...")
        
        processed_data = data.copy()
        
        if self.action == 'clip':
            # 裁剪异常值
            for column, bounds in self.outlier_bounds.items():
                if column in data.columns:
                    lower_bound, upper_bound = bounds
                    processed_data[column] = processed_data[column].clip(
                        lower=lower_bound, upper=upper_bound
                    )
        elif self.action == 'remove':
            # 移除异常值行
            if self.outlier_indices:
                processed_data = processed_data.drop(index=self.outlier_indices)
        
        logger.info("异常值处理完成")
        return processed_data
    
    def _fit_iqr_detector(self, data: pd.DataFrame):
        """拟合IQR异常检测"""
        for column in data.columns:
            Q1 = data[column].quantile(0.25)
            Q3 = data[column].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            self.outlier_bounds[column] = (lower_bound, upper_bound)
            
            # 记录异常值索引
            outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)].index
            self.outlier_indices.update(outliers)
    
    def _fit_zscore_detector(self, data: pd.DataFrame):
        """拟合Z-score异常检测"""
        threshold = self.config.get('zscore_threshold', 3)
        
        for column in data.columns:
            mean_val = data[column].mean()
            std_val = data[column].std()
            
            lower_bound = mean_val - threshold * std_val
            upper_bound = mean_val + threshold * std_val
            
            self.outlier_bounds[column] = (lower_bound, upper_bound)
            
            # 记录异常值索引
            z_scores = np.abs((data[column] - mean_val) / std_val)
            outliers = data[z_scores > threshold].index
            self.outlier_indices.update(outliers)
    
    def _fit_dbscan_detector(self, data: pd.DataFrame):
        """拟合DBSCAN异常检测"""
        try:
            dbscan = DBSCAN(eps=0.5, min_samples=5)
            clusters = dbscan.fit_predict(data)
            
            # -1表示异常点
            outlier_mask = clusters == -1
            self.outlier_indices.update(data[outlier_mask].index)
            
            logger.info(f"DBSCAN检测到 {sum(outlier_mask)} 个异常点")
        except Exception as e:
            logger.warning(f"DBSCAN异常检测失败: {e}")
    
    def _calculate_outlier_stats(self, data: pd.DataFrame):
        """计算异常值统计信息"""
        self.preprocessing_stats = {
            'detection_method': self.method,
            'outlier_action': self.action,
            'outlier_count': len(self.outlier_indices),
            'outlier_rate': len(self.outlier_indices) / len(data),
            'outlier_bounds': self.outlier_bounds
        }

class DataPreprocessor:
    """
    综合数据预处理器
    
    整合多种预处理方法，提供完整的数据预处理管道
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化综合预处理器
        
        Args:
            config: 预处理配置
        """
        self.config = config or {}
        
        # 初始化各个预处理组件
        self.normalizer = LayeredNormalizer(config.get('normalizer', {}))
        self.feature_selector = IntelligentFeatureSelector(
            target_features=config.get('target_features', 22),
            config=config.get('feature_selector', {})
        )
        self.imputer = AdvancedImputer(
            strategy=config.get('imputation_strategy', 'auto'),
            config=config.get('imputer', {})
        )
        self.outlier_detector = OutlierDetector(
            method=config.get('outlier_method', 'iqr'),
            action=config.get('outlier_action', 'clip'),
            config=config.get('outlier_detector', {})
        )
        
        self.is_fitted = False
        self.preprocessing_pipeline = []
        self.final_stats = {}
        
    def fit(self, data: pd.DataFrame, target: Optional[pd.Series] = None) -> 'DataPreprocessor':
        """
        拟合完整的预处理管道
        
        Args:
            data: 输入数据
            target: 目标变量（可选）
            
        Returns:
            self: 拟合后的预处理器
        """
        logger.info("开始拟合综合数据预处理器...")
        
        current_data = data.copy()
        
        # 1. 缺失值处理
        if self.config.get('handle_missing', True):
            logger.info("步骤1: 处理缺失值")
            self.imputer.fit(current_data)
            current_data = self.imputer.transform(current_data)
            self.preprocessing_pipeline.append('imputation')
        
        # 2. 异常值检测和处理
        if self.config.get('handle_outliers', True):
            logger.info("步骤2: 处理异常值")
            self.outlier_detector.fit(current_data)
            current_data = self.outlier_detector.transform(current_data)
            self.preprocessing_pipeline.append('outlier_detection')
        
        # 3. 特征选择
        if self.config.get('feature_selection', True):
            logger.info("步骤3: 特征选择")
            self.feature_selector.fit(current_data, target)
            current_data = self.feature_selector.transform(current_data)
            self.preprocessing_pipeline.append('feature_selection')
        
        # 4. 数据标准化
        if self.config.get('normalization', True):
            logger.info("步骤4: 数据标准化")
            self.normalizer.fit(current_data)
            current_data = self.normalizer.transform(current_data)
            self.preprocessing_pipeline.append('normalization')
        
        # 计算最终统计信息
        self._calculate_final_stats(data, current_data)
        
        self.is_fitted = True
        logger.info("综合数据预处理器拟合完成")
        
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        应用完整的预处理管道
        
        Args:
            data: 输入数据
            
        Returns:
            pd.DataFrame: 预处理后的数据
        """
        if not self.is_fitted:
            raise ValueError("预处理器尚未拟合，请先调用 fit() 方法")
        
        logger.info("开始应用完整预处理管道...")
        
        current_data = data.copy()
        
        # 按照拟合时的顺序应用预处理
        for step in self.preprocessing_pipeline:
            if step == 'imputation':
                current_data = self.imputer.transform(current_data)
            elif step == 'outlier_detection':
                current_data = self.outlier_detector.transform(current_data)
            elif step == 'feature_selection':
                current_data = self.feature_selector.transform(current_data)
            elif step == 'normalization':
                current_data = self.normalizer.transform(current_data)
        
        logger.info("完整预处理管道应用完成")
        return current_data
    
    def fit_transform(self, data: pd.DataFrame, target: Optional[pd.Series] = None) -> pd.DataFrame:
        """拟合并变换数据"""
        return self.fit(data, target).transform(data)
    
    def get_preprocessing_report(self) -> Dict:
        """获取预处理报告"""
        report = {
            'pipeline_steps': self.preprocessing_pipeline,
            'final_stats': self.final_stats,
            'component_stats': {}
        }
        
        # 收集各组件的统计信息
        if 'imputation' in self.preprocessing_pipeline:
            report['component_stats']['imputation'] = self.imputer.get_stats()
        
        if 'outlier_detection' in self.preprocessing_pipeline:
            report['component_stats']['outlier_detection'] = self.outlier_detector.get_stats()
        
        if 'feature_selection' in self.preprocessing_pipeline:
            report['component_stats']['feature_selection'] = self.feature_selector.get_stats()
        
        if 'normalization' in self.preprocessing_pipeline:
            report['component_stats']['normalization'] = self.normalizer.get_stats()
        
        return report
    
    def _calculate_final_stats(self, original_data: pd.DataFrame, processed_data: pd.DataFrame):
        """计算最终统计信息"""
        self.final_stats = {
            'original_shape': original_data.shape,
            'processed_shape': processed_data.shape,
            'feature_reduction_rate': 1 - (processed_data.shape[1] / original_data.shape[1]),
            'sample_reduction_rate': 1 - (processed_data.shape[0] / original_data.shape[0]),
            'data_quality_improvement': {
                'missing_values_removed': original_data.isnull().sum().sum() - processed_data.isnull().sum().sum(),
                'outliers_handled': len(self.outlier_detector.outlier_indices) if hasattr(self.outlier_detector, 'outlier_indices') else 0
            },
            'processing_pipeline': self.preprocessing_pipeline
        }

# 便捷函数
def create_preprocessor(config: Optional[Dict] = None) -> DataPreprocessor:
    """
    创建预处理器的便捷函数
    
    Args:
        config: 预处理配置
        
    Returns:
        DataPreprocessor: 配置好的预处理器
    """
    default_config = {
        'handle_missing': True,
        'handle_outliers': True,
        'feature_selection': True,
        'normalization': True,
        'target_features': 22,
        'imputation_strategy': 'auto',
        'outlier_method': 'iqr',
        'outlier_action': 'clip'
    }
    
    if config:
        default_config.update(config)
    
    return DataPreprocessor(default_config)

def preprocess_student_data(data: pd.DataFrame, 
                          target: Optional[pd.Series] = None,
                          config: Optional[Dict] = None) -> Tuple[pd.DataFrame, Dict]:
    """
    学生数据预处理的便捷函数
    
    Args:
        data: 学生数据
        target: 目标变量
        config: 预处理配置
        
    Returns:
        Tuple[pd.DataFrame, Dict]: 预处理后的数据和报告
    """
    preprocessor = create_preprocessor(config)
    processed_data = preprocessor.fit_transform(data, target)
    report = preprocessor.get_preprocessing_report()
    
    return processed_data, report