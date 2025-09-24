"""
数据验证系统模块
Author: sunsky

功能:
- 数据完整性检查和验证
- 数据一致性验证和冲突检测
- 数据质量评估和评分
- 数据血缘追踪和审计

基于网络最佳实践:
- 实现多层次数据验证策略
- 支持实时和批量验证模式
- 提供详细的验证报告和建议
- 集成数据质量监控和告警

TODO:
- 添加自动化数据修复建议
- 实现数据质量趋势分析
- 支持自定义验证规则
- 添加数据合规性检查
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple, Any, Callable
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
import json
import warnings
warnings.filterwarnings('ignore')

# 配置日志
logger = logging.getLogger(__name__)

class ValidationLevel(Enum):
    """验证级别枚举"""
    BASIC = "basic"
    STANDARD = "standard"
    COMPREHENSIVE = "comprehensive"
    STRICT = "strict"

class ValidationStatus(Enum):
    """验证状态枚举"""
    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"
    SKIPPED = "skipped"

@dataclass
class ValidationResult:
    """验证结果数据类"""
    rule_name: str
    status: ValidationStatus
    score: float
    message: str
    details: Dict[str, Any]
    timestamp: str
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'rule_name': self.rule_name,
            'status': self.status.value,
            'score': self.score,
            'message': self.message,
            'details': self.details,
            'timestamp': self.timestamp
        }

class BaseValidator(ABC):
    """数据验证器基类"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化验证器
        
        Args:
            config: 验证器配置参数
        """
        self.config = config or {}
        self.validation_rules = []
        self.validation_results = []
        
    @abstractmethod
    def validate(self, data: pd.DataFrame) -> List[ValidationResult]:
        """执行验证"""
        pass
    
    def add_rule(self, rule: Callable):
        """添加验证规则"""
        self.validation_rules.append(rule)
    
    def get_validation_summary(self) -> Dict[str, Any]:
        """获取验证摘要"""
        if not self.validation_results:
            return {}
        
        total_rules = len(self.validation_results)
        passed_rules = sum(1 for r in self.validation_results if r.status == ValidationStatus.PASSED)
        warning_rules = sum(1 for r in self.validation_results if r.status == ValidationStatus.WARNING)
        failed_rules = sum(1 for r in self.validation_results if r.status == ValidationStatus.FAILED)
        
        avg_score = np.mean([r.score for r in self.validation_results])
        
        return {
            'total_rules': total_rules,
            'passed_rules': passed_rules,
            'warning_rules': warning_rules,
            'failed_rules': failed_rules,
            'pass_rate': passed_rules / total_rules if total_rules > 0 else 0,
            'average_score': avg_score,
            'overall_status': self._determine_overall_status()
        }
    
    def _determine_overall_status(self) -> ValidationStatus:
        """确定总体验证状态"""
        if not self.validation_results:
            return ValidationStatus.SKIPPED
        
        failed_count = sum(1 for r in self.validation_results if r.status == ValidationStatus.FAILED)
        warning_count = sum(1 for r in self.validation_results if r.status == ValidationStatus.WARNING)
        
        if failed_count > 0:
            return ValidationStatus.FAILED
        elif warning_count > 0:
            return ValidationStatus.WARNING
        else:
            return ValidationStatus.PASSED

class CompletenessValidator(BaseValidator):
    """
    完整性验证器
    
    检查数据的完整性，包括:
    - 缺失值检查
    - 必需字段验证
    - 数据覆盖率分析
    """
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        # 必需字段配置
        self.required_fields = config.get('required_fields', [
            'student_id', 'math_score', 'reading_score', 'writing_score'
        ])
        
        # 完整性阈值
        self.completeness_thresholds = config.get('completeness_thresholds', {
            'critical': 0.95,  # 关键字段完整性阈值
            'important': 0.85, # 重要字段完整性阈值
            'optional': 0.70   # 可选字段完整性阈值
        })
        
        # 字段重要性分类
        self.field_importance = config.get('field_importance', {
            'critical': ['student_id', 'math_score', 'reading_score', 'writing_score'],
            'important': ['attendance_rate', 'study_time', 'sleep_hours'],
            'optional': ['social_time', 'exercise_hours', 'screen_time']
        })
    
    def validate(self, data: pd.DataFrame) -> List[ValidationResult]:
        """
        执行完整性验证
        
        Args:
            data: 待验证的数据
            
        Returns:
            List[ValidationResult]: 验证结果列表
        """
        logger.info("开始执行完整性验证...")
        
        self.validation_results = []
        
        # 1. 必需字段检查
        self._validate_required_fields(data)
        
        # 2. 缺失值分析
        self._validate_missing_values(data)
        
        # 3. 数据覆盖率检查
        self._validate_data_coverage(data)
        
        # 4. 字段完整性评分
        self._validate_field_completeness(data)
        
        logger.info(f"完整性验证完成，共执行 {len(self.validation_results)} 项检查")
        
        return self.validation_results
    
    def _validate_required_fields(self, data: pd.DataFrame):
        """验证必需字段"""
        missing_fields = [field for field in self.required_fields if field not in data.columns]
        
        if missing_fields:
            result = ValidationResult(
                rule_name="required_fields_check",
                status=ValidationStatus.FAILED,
                score=0.0,
                message=f"缺少必需字段: {missing_fields}",
                details={
                    'missing_fields': missing_fields,
                    'required_fields': self.required_fields,
                    'available_fields': list(data.columns)
                },
                timestamp=datetime.now().isoformat()
            )
        else:
            result = ValidationResult(
                rule_name="required_fields_check",
                status=ValidationStatus.PASSED,
                score=1.0,
                message="所有必需字段都存在",
                details={
                    'required_fields': self.required_fields,
                    'all_present': True
                },
                timestamp=datetime.now().isoformat()
            )
        
        self.validation_results.append(result)
    
    def _validate_missing_values(self, data: pd.DataFrame):
        """验证缺失值"""
        total_values = data.size
        missing_values = data.isnull().sum().sum()
        missing_rate = missing_values / total_values
        
        # 按列分析缺失值
        column_missing = data.isnull().sum()
        columns_with_missing = column_missing[column_missing > 0]
        
        # 确定验证状态
        if missing_rate <= 0.05:  # 缺失率小于5%
            status = ValidationStatus.PASSED
            score = 1.0 - missing_rate
        elif missing_rate <= 0.15:  # 缺失率5%-15%
            status = ValidationStatus.WARNING
            score = 0.8 - missing_rate
        else:  # 缺失率大于15%
            status = ValidationStatus.FAILED
            score = max(0.0, 0.5 - missing_rate)
        
        result = ValidationResult(
            rule_name="missing_values_check",
            status=status,
            score=score,
            message=f"数据缺失率: {missing_rate:.2%}",
            details={
                'total_values': int(total_values),
                'missing_values': int(missing_values),
                'missing_rate': missing_rate,
                'columns_with_missing': columns_with_missing.to_dict(),
                'worst_column': columns_with_missing.idxmax() if len(columns_with_missing) > 0 else None,
                'worst_missing_rate': columns_with_missing.max() / len(data) if len(columns_with_missing) > 0 else 0
            },
            timestamp=datetime.now().isoformat()
        )
        
        self.validation_results.append(result)
    
    def _validate_data_coverage(self, data: pd.DataFrame):
        """验证数据覆盖率"""
        # 检查学生ID的唯一性和覆盖率
        if 'student_id' in data.columns:
            unique_students = data['student_id'].nunique()
            total_records = len(data)
            
            # 检查是否有重复的学生ID
            duplicate_students = data['student_id'].duplicated().sum()
            
            coverage_score = unique_students / max(total_records, 1)
            
            if duplicate_students == 0 and coverage_score >= 0.95:
                status = ValidationStatus.PASSED
                score = coverage_score
            elif duplicate_students > 0:
                status = ValidationStatus.WARNING
                score = max(0.5, coverage_score - 0.1)
            else:
                status = ValidationStatus.FAILED
                score = coverage_score
            
            result = ValidationResult(
                rule_name="data_coverage_check",
                status=status,
                score=score,
                message=f"数据覆盖率: {coverage_score:.2%}, 重复学生: {duplicate_students}",
                details={
                    'unique_students': int(unique_students),
                    'total_records': int(total_records),
                    'duplicate_students': int(duplicate_students),
                    'coverage_rate': coverage_score
                },
                timestamp=datetime.now().isoformat()
            )
            
            self.validation_results.append(result)
    
    def _validate_field_completeness(self, data: pd.DataFrame):
        """验证字段完整性"""
        for importance_level, fields in self.field_importance.items():
            threshold = self.completeness_thresholds.get(importance_level, 0.8)
            
            field_scores = []
            field_details = {}
            
            for field in fields:
                if field in data.columns:
                    completeness = 1 - (data[field].isnull().sum() / len(data))
                    field_scores.append(completeness)
                    field_details[field] = {
                        'completeness': completeness,
                        'missing_count': int(data[field].isnull().sum()),
                        'total_count': len(data)
                    }
                else:
                    field_scores.append(0.0)
                    field_details[field] = {
                        'completeness': 0.0,
                        'missing_count': len(data),
                        'total_count': len(data),
                        'field_missing': True
                    }
            
            avg_completeness = np.mean(field_scores) if field_scores else 0.0
            
            # 确定验证状态
            if avg_completeness >= threshold:
                status = ValidationStatus.PASSED
                score = avg_completeness
            elif avg_completeness >= threshold * 0.8:
                status = ValidationStatus.WARNING
                score = avg_completeness * 0.8
            else:
                status = ValidationStatus.FAILED
                score = avg_completeness * 0.5
            
            result = ValidationResult(
                rule_name=f"{importance_level}_fields_completeness",
                status=status,
                score=score,
                message=f"{importance_level.title()}字段完整性: {avg_completeness:.2%}",
                details={
                    'importance_level': importance_level,
                    'threshold': threshold,
                    'average_completeness': avg_completeness,
                    'field_details': field_details,
                    'fields_checked': fields
                },
                timestamp=datetime.now().isoformat()
            )
            
            self.validation_results.append(result)

class ConsistencyValidator(BaseValidator):
    """
    一致性验证器
    
    检查数据的一致性，包括:
    - 数据类型一致性
    - 数值范围一致性
    - 逻辑关系一致性
    - 跨字段一致性
    """
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        # 数据类型期望
        self.expected_dtypes = config.get('expected_dtypes', {
            'student_id': ['int64', 'Int64'],
            'math_score': ['float64', 'int64'],
            'reading_score': ['float64', 'int64'],
            'writing_score': ['float64', 'int64'],
            'attendance_rate': ['float64'],
            'study_time': ['float64', 'int64'],
            'sleep_hours': ['float64', 'int64']
        })
        
        # 数值范围期望
        self.expected_ranges = config.get('expected_ranges', {
            'math_score': (0, 100),
            'reading_score': (0, 100),
            'writing_score': (0, 100),
            'attendance_rate': (0, 1),
            'study_time': (0, 16),
            'sleep_hours': (4, 12),
            'exercise_hours': (0, 8),
            'social_time': (0, 12),
            'screen_time': (0, 12)
        })
        
        # 逻辑关系规则
        self.logical_rules = config.get('logical_rules', [
            {
                'name': 'time_budget_consistency',
                'description': '时间分配总和不应超过24小时',
                'fields': ['study_time', 'sleep_hours', 'exercise_hours', 'social_time'],
                'rule': lambda data: (data.sum(axis=1) <= 24).all()
            },
            {
                'name': 'score_gpa_consistency',
                'description': 'GPA应与各科成绩一致',
                'fields': ['math_score', 'reading_score', 'writing_score', 'current_gpa'],
                'rule': lambda data: True  # 复杂规则在具体方法中实现
            }
        ])
    
    def validate(self, data: pd.DataFrame) -> List[ValidationResult]:
        """
        执行一致性验证
        
        Args:
            data: 待验证的数据
            
        Returns:
            List[ValidationResult]: 验证结果列表
        """
        logger.info("开始执行一致性验证...")
        
        self.validation_results = []
        
        # 1. 数据类型一致性检查
        self._validate_data_types(data)
        
        # 2. 数值范围一致性检查
        self._validate_value_ranges(data)
        
        # 3. 逻辑关系一致性检查
        self._validate_logical_consistency(data)
        
        # 4. 跨字段一致性检查
        self._validate_cross_field_consistency(data)
        
        logger.info(f"一致性验证完成，共执行 {len(self.validation_results)} 项检查")
        
        return self.validation_results
    
    def _validate_data_types(self, data: pd.DataFrame):
        """验证数据类型一致性"""
        type_issues = []
        correct_types = 0
        total_checked = 0
        
        for field, expected_types in self.expected_dtypes.items():
            if field in data.columns:
                actual_type = str(data[field].dtype)
                total_checked += 1
                
                if actual_type in expected_types:
                    correct_types += 1
                else:
                    type_issues.append({
                        'field': field,
                        'expected': expected_types,
                        'actual': actual_type
                    })
        
        if type_issues:
            status = ValidationStatus.WARNING
            score = correct_types / total_checked if total_checked > 0 else 0
            message = f"发现 {len(type_issues)} 个数据类型不匹配"
        else:
            status = ValidationStatus.PASSED
            score = 1.0
            message = "所有字段数据类型正确"
        
        result = ValidationResult(
            rule_name="data_types_consistency",
            status=status,
            score=score,
            message=message,
            details={
                'total_checked': total_checked,
                'correct_types': correct_types,
                'type_issues': type_issues
            },
            timestamp=datetime.now().isoformat()
        )
        
        self.validation_results.append(result)
    
    def _validate_value_ranges(self, data: pd.DataFrame):
        """验证数值范围一致性"""
        range_violations = []
        total_values_checked = 0
        valid_values = 0
        
        for field, (min_val, max_val) in self.expected_ranges.items():
            if field in data.columns:
                field_data = data[field].dropna()
                
                if len(field_data) > 0:
                    total_values_checked += len(field_data)
                    
                    # 检查范围违规
                    out_of_range = (field_data < min_val) | (field_data > max_val)
                    violations_count = out_of_range.sum()
                    valid_count = len(field_data) - violations_count
                    valid_values += valid_count
                    
                    if violations_count > 0:
                        range_violations.append({
                            'field': field,
                            'expected_range': (min_val, max_val),
                            'violations_count': int(violations_count),
                            'total_values': len(field_data),
                            'violation_rate': violations_count / len(field_data),
                            'min_violation': field_data[field_data < min_val].min() if (field_data < min_val).any() else None,
                            'max_violation': field_data[field_data > max_val].max() if (field_data > max_val).any() else None
                        })
        
        if range_violations:
            violation_rate = 1 - (valid_values / total_values_checked) if total_values_checked > 0 else 0
            
            if violation_rate <= 0.05:
                status = ValidationStatus.WARNING
                score = 0.8
            else:
                status = ValidationStatus.FAILED
                score = max(0.0, 0.5 - violation_rate)
            
            message = f"发现 {len(range_violations)} 个字段存在范围违规"
        else:
            status = ValidationStatus.PASSED
            score = 1.0
            message = "所有数值都在预期范围内"
        
        result = ValidationResult(
            rule_name="value_ranges_consistency",
            status=status,
            score=score,
            message=message,
            details={
                'total_values_checked': total_values_checked,
                'valid_values': valid_values,
                'range_violations': range_violations
            },
            timestamp=datetime.now().isoformat()
        )
        
        self.validation_results.append(result)
    
    def _validate_logical_consistency(self, data: pd.DataFrame):
        """验证逻辑关系一致性"""
        for rule_config in self.logical_rules:
            rule_name = rule_config['name']
            rule_description = rule_config['description']
            required_fields = rule_config['fields']
            
            # 检查所需字段是否存在
            available_fields = [f for f in required_fields if f in data.columns]
            
            if len(available_fields) < len(required_fields):
                result = ValidationResult(
                    rule_name=rule_name,
                    status=ValidationStatus.SKIPPED,
                    score=0.0,
                    message=f"跳过检查，缺少必需字段: {set(required_fields) - set(available_fields)}",
                    details={
                        'required_fields': required_fields,
                        'available_fields': available_fields,
                        'missing_fields': list(set(required_fields) - set(available_fields))
                    },
                    timestamp=datetime.now().isoformat()
                )
                self.validation_results.append(result)
                continue
            
            # 执行具体的逻辑检查
            if rule_name == 'time_budget_consistency':
                self._check_time_budget_consistency(data, available_fields)
            elif rule_name == 'score_gpa_consistency':
                self._check_score_gpa_consistency(data, available_fields)
    
    def _check_time_budget_consistency(self, data: pd.DataFrame, time_fields: List[str]):
        """检查时间预算一致性"""
        time_data = data[time_fields].fillna(0)
        total_time = time_data.sum(axis=1)
        
        # 检查超过24小时的记录
        excessive_time = total_time > 24
        violations_count = excessive_time.sum()
        
        if violations_count > 0:
            violation_rate = violations_count / len(data)
            
            if violation_rate <= 0.1:
                status = ValidationStatus.WARNING
                score = 0.7
            else:
                status = ValidationStatus.FAILED
                score = max(0.0, 0.5 - violation_rate)
            
            message = f"{violations_count} 条记录的时间分配超过24小时"
        else:
            status = ValidationStatus.PASSED
            score = 1.0
            message = "所有记录的时间分配都合理"
        
        result = ValidationResult(
            rule_name="time_budget_consistency",
            status=status,
            score=score,
            message=message,
            details={
                'violations_count': int(violations_count),
                'total_records': len(data),
                'violation_rate': violations_count / len(data),
                'max_total_time': float(total_time.max()),
                'avg_total_time': float(total_time.mean()),
                'time_fields_checked': time_fields
            },
            timestamp=datetime.now().isoformat()
        )
        
        self.validation_results.append(result)
    
    def _check_score_gpa_consistency(self, data: pd.DataFrame, score_fields: List[str]):
        """检查成绩与GPA一致性"""
        score_cols = [f for f in score_fields if 'score' in f]
        
        if 'current_gpa' in data.columns and len(score_cols) >= 2:
            # 计算期望的GPA
            avg_score = data[score_cols].mean(axis=1)
            expected_gpa = avg_score / 25.0  # 假设100分制转4.0制
            
            actual_gpa = data['current_gpa']
            
            # 计算GPA差异
            gpa_diff = np.abs(expected_gpa - actual_gpa).fillna(0)
            large_diff = gpa_diff > 0.5  # GPA差异超过0.5
            violations_count = large_diff.sum()
            
            if violations_count > 0:
                violation_rate = violations_count / len(data)
                
                if violation_rate <= 0.1:
                    status = ValidationStatus.WARNING
                    score = 0.8
                else:
                    status = ValidationStatus.FAILED
                    score = max(0.0, 0.6 - violation_rate)
                
                message = f"{violations_count} 条记录的GPA与成绩不一致"
            else:
                status = ValidationStatus.PASSED
                score = 1.0
                message = "GPA与各科成绩基本一致"
            
            result = ValidationResult(
                rule_name="score_gpa_consistency",
                status=status,
                score=score,
                message=message,
                details={
                    'violations_count': int(violations_count),
                    'total_records': len(data),
                    'violation_rate': violations_count / len(data),
                    'max_gpa_diff': float(gpa_diff.max()),
                    'avg_gpa_diff': float(gpa_diff.mean()),
                    'score_fields_used': score_cols
                },
                timestamp=datetime.now().isoformat()
            )
            
            self.validation_results.append(result)
    
    def _validate_cross_field_consistency(self, data: pd.DataFrame):
        """验证跨字段一致性"""
        # 检查相关字段的相关性
        correlations_to_check = [
            ('study_time', 'math_score', 0.1, 0.7),  # 学习时间与数学成绩应有正相关
            ('attendance_rate', 'math_score', 0.1, 0.6),  # 出勤率与成绩应有正相关
            ('sleep_hours', 'math_score', 0.0, 0.4),  # 睡眠与成绩应有适度正相关
        ]
        
        correlation_issues = []
        
        for field1, field2, min_corr, max_corr in correlations_to_check:
            if field1 in data.columns and field2 in data.columns:
                # 计算相关系数
                corr_data = data[[field1, field2]].dropna()
                
                if len(corr_data) > 10:  # 至少需要10个样本
                    correlation = corr_data[field1].corr(corr_data[field2])
                    
                    if pd.isna(correlation) or correlation < min_corr or correlation > max_corr:
                        correlation_issues.append({
                            'field1': field1,
                            'field2': field2,
                            'expected_range': (min_corr, max_corr),
                            'actual_correlation': correlation,
                            'sample_size': len(corr_data)
                        })
        
        if correlation_issues:
            status = ValidationStatus.WARNING
            score = 0.6
            message = f"发现 {len(correlation_issues)} 个字段间相关性异常"
        else:
            status = ValidationStatus.PASSED
            score = 1.0
            message = "字段间相关性正常"
        
        result = ValidationResult(
            rule_name="cross_field_consistency",
            status=status,
            score=score,
            message=message,
            details={
                'correlation_issues': correlation_issues,
                'correlations_checked': len(correlations_to_check)
            },
            timestamp=datetime.now().isoformat()
        )
        
        self.validation_results.append(result)

class QualityValidator(BaseValidator):
    """
    质量验证器
    
    评估数据的整体质量，包括:
    - 数据准确性评估
    - 数据新鲜度检查
    - 数据唯一性验证
    - 数据完整性评分
    """
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        # 质量评估权重
        self.quality_weights = config.get('quality_weights', {
            'accuracy': 0.3,
            'completeness': 0.25,
            'consistency': 0.2,
            'uniqueness': 0.15,
            'timeliness': 0.1
        })
        
        # 质量阈值
        self.quality_thresholds = config.get('quality_thresholds', {
            'excellent': 0.9,
            'good': 0.8,
            'acceptable': 0.7,
            'poor': 0.5
        })
    
    def validate(self, data: pd.DataFrame) -> List[ValidationResult]:
        """
        执行质量验证
        
        Args:
            data: 待验证的数据
            
        Returns:
            List[ValidationResult]: 验证结果列表
        """
        logger.info("开始执行质量验证...")
        
        self.validation_results = []
        
        # 1. 数据准确性评估
        accuracy_score = self._assess_accuracy(data)
        
        # 2. 数据完整性评估
        completeness_score = self._assess_completeness(data)
        
        # 3. 数据一致性评估
        consistency_score = self._assess_consistency(data)
        
        # 4. 数据唯一性评估
        uniqueness_score = self._assess_uniqueness(data)
        
        # 5. 数据时效性评估
        timeliness_score = self._assess_timeliness(data)
        
        # 6. 计算综合质量分数
        overall_score = self._calculate_overall_quality_score({
            'accuracy': accuracy_score,
            'completeness': completeness_score,
            'consistency': consistency_score,
            'uniqueness': uniqueness_score,
            'timeliness': timeliness_score
        })
        
        logger.info(f"质量验证完成，综合质量分数: {overall_score:.3f}")
        
        return self.validation_results
    
    def _assess_accuracy(self, data: pd.DataFrame) -> float:
        """评估数据准确性"""
        accuracy_checks = []
        
        # 检查数值字段的合理性
        numeric_fields = data.select_dtypes(include=[np.number]).columns
        
        for field in numeric_fields:
            if field in self.expected_ranges:
                min_val, max_val = self.expected_ranges[field]
                valid_values = ((data[field] >= min_val) & (data[field] <= max_val)).sum()
                total_values = data[field].notna().sum()
                
                if total_values > 0:
                    field_accuracy = valid_values / total_values
                    accuracy_checks.append(field_accuracy)
        
        # 检查分类字段的有效性
        categorical_fields = data.select_dtypes(include=['object', 'category']).columns
        
        for field in categorical_fields:
            # 检查是否有明显的数据输入错误（如异常长度的字符串）
            if field in data.columns:
                string_lengths = data[field].astype(str).str.len()
                reasonable_length = string_lengths <= 50  # 假设合理长度不超过50字符
                field_accuracy = reasonable_length.sum() / len(data)
                accuracy_checks.append(field_accuracy)
        
        accuracy_score = np.mean(accuracy_checks) if accuracy_checks else 0.8
        
        # 确定验证状态
        if accuracy_score >= 0.95:
            status = ValidationStatus.PASSED
        elif accuracy_score >= 0.85:
            status = ValidationStatus.WARNING
        else:
            status = ValidationStatus.FAILED
        
        result = ValidationResult(
            rule_name="data_accuracy_assessment",
            status=status,
            score=accuracy_score,
            message=f"数据准确性评分: {accuracy_score:.3f}",
            details={
                'accuracy_score': accuracy_score,
                'checks_performed': len(accuracy_checks),
                'numeric_fields_checked': len([f for f in numeric_fields if f in self.expected_ranges]),
                'categorical_fields_checked': len(categorical_fields)
            },
            timestamp=datetime.now().isoformat()
        )
        
        self.validation_results.append(result)
        
        return accuracy_score
    
    def _assess_completeness(self, data: pd.DataFrame) -> float:
        """评估数据完整性"""
        total_values = data.size
        non_null_values = data.notna().sum().sum()
        completeness_score = non_null_values / total_values if total_values > 0 else 0
        
        # 确定验证状态
        if completeness_score >= 0.95:
            status = ValidationStatus.PASSED
        elif completeness_score >= 0.85:
            status = ValidationStatus.WARNING
        else:
            status = ValidationStatus.FAILED
        
        result = ValidationResult(
            rule_name="data_completeness_assessment",
            status=status,
            score=completeness_score,
            message=f"数据完整性评分: {completeness_score:.3f}",
            details={
                'completeness_score': completeness_score,
                'total_values': int(total_values),
                'non_null_values': int(non_null_values),
                'missing_values': int(total_values - non_null_values)
            },
            timestamp=datetime.now().isoformat()
        )
        
        self.validation_results.append(result)
        
        return completeness_score
    
    def _assess_consistency(self, data: pd.DataFrame) -> float:
        """评估数据一致性"""
        consistency_checks = []
        
        # 检查数值字段的分布一致性
        numeric_fields = data.select_dtypes(include=[np.number]).columns
        
        for field in numeric_fields:
            if len(data[field].dropna()) > 10:
                # 检查是否有异常的分布（如过多的极值）
                field_data = data[field].dropna()
                q1, q3 = field_data.quantile([0.25, 0.75])
                iqr = q3 - q1
                
                if iqr > 0:
                    outliers = ((field_data < q1 - 1.5 * iqr) | (field_data > q3 + 1.5 * iqr)).sum()
                    outlier_rate = outliers / len(field_data)
                    consistency_score = 1 - min(outlier_rate, 0.5)  # 异常值率不超过50%
                    consistency_checks.append(consistency_score)
        
        consistency_score = np.mean(consistency_checks) if consistency_checks else 0.8
        
        # 确定验证状态
        if consistency_score >= 0.9:
            status = ValidationStatus.PASSED
        elif consistency_score >= 0.8:
            status = ValidationStatus.WARNING
        else:
            status = ValidationStatus.FAILED
        
        result = ValidationResult(
            rule_name="data_consistency_assessment",
            status=status,
            score=consistency_score,
            message=f"数据一致性评分: {consistency_score:.3f}",
            details={
                'consistency_score': consistency_score,
                'fields_checked': len(consistency_checks)
            },
            timestamp=datetime.now().isoformat()
        )
        
        self.validation_results.append(result)
        
        return consistency_score
    
    def _assess_uniqueness(self, data: pd.DataFrame) -> float:
        """评估数据唯一性"""
        if 'student_id' in data.columns:
            unique_students = data['student_id'].nunique()
            total_records = len(data)
            uniqueness_score = unique_students / total_records if total_records > 0 else 0
        else:
            # 如果没有student_id，检查整行的唯一性
            unique_rows = len(data.drop_duplicates())
            total_rows = len(data)
            uniqueness_score = unique_rows / total_rows if total_rows > 0 else 0
        
        # 确定验证状态
        if uniqueness_score >= 0.95:
            status = ValidationStatus.PASSED
        elif uniqueness_score >= 0.9:
            status = ValidationStatus.WARNING
        else:
            status = ValidationStatus.FAILED
        
        result = ValidationResult(
            rule_name="data_uniqueness_assessment",
            status=status,
            score=uniqueness_score,
            message=f"数据唯一性评分: {uniqueness_score:.3f}",
            details={
                'uniqueness_score': uniqueness_score,
                'unique_records': int(data['student_id'].nunique() if 'student_id' in data.columns else len(data.drop_duplicates())),
                'total_records': len(data)
            },
            timestamp=datetime.now().isoformat()
        )
        
        self.validation_results.append(result)
        
        return uniqueness_score
    
    def _assess_timeliness(self, data: pd.DataFrame) -> float:
        """评估数据时效性"""
        # 由于这是模拟数据，我们假设数据是新鲜的
        # 在实际应用中，这里会检查数据的时间戳
        timeliness_score = 0.9  # 假设数据相对新鲜
        
        status = ValidationStatus.PASSED
        
        result = ValidationResult(
            rule_name="data_timeliness_assessment",
            status=status,
            score=timeliness_score,
            message=f"数据时效性评分: {timeliness_score:.3f}",
            details={
                'timeliness_score': timeliness_score,
                'assessment_note': '基于模拟数据的时效性评估'
            },
            timestamp=datetime.now().isoformat()
        )
        
        self.validation_results.append(result)
        
        return timeliness_score
    
    def _calculate_overall_quality_score(self, dimension_scores: Dict[str, float]) -> float:
        """计算综合质量分数"""
        weighted_score = sum(
            score * self.quality_weights.get(dimension, 0.2)
            for dimension, score in dimension_scores.items()
        )
        
        # 确定质量等级
        if weighted_score >= self.quality_thresholds['excellent']:
            quality_level = 'excellent'
            status = ValidationStatus.PASSED
        elif weighted_score >= self.quality_thresholds['good']:
            quality_level = 'good'
            status = ValidationStatus.PASSED
        elif weighted_score >= self.quality_thresholds['acceptable']:
            quality_level = 'acceptable'
            status = ValidationStatus.WARNING
        else:
            quality_level = 'poor'
            status = ValidationStatus.FAILED
        
        result = ValidationResult(
            rule_name="overall_quality_assessment",
            status=status,
            score=weighted_score,
            message=f"综合数据质量: {quality_level} ({weighted_score:.3f})",
            details={
                'overall_score': weighted_score,
                'quality_level': quality_level,
                'dimension_scores': dimension_scores,
                'quality_weights': self.quality_weights,
                'quality_thresholds': self.quality_thresholds
            },
            timestamp=datetime.now().isoformat()
        )
        
        self.validation_results.append(result)
        
        return weighted_score

class DataValidator:
    """
    综合数据验证器
    
    整合多种验证器，提供完整的数据验证服务
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化综合数据验证器
        
        Args:
            config: 验证器配置
        """
        self.config = config or {}
        
        # 初始化各个验证器
        self.completeness_validator = CompletenessValidator(config.get('completeness', {}))
        self.consistency_validator = ConsistencyValidator(config.get('consistency', {}))
        self.quality_validator = QualityValidator(config.get('quality', {}))
        
        # 验证级别
        self.validation_level = ValidationLevel(config.get('validation_level', 'standard'))
        
        # 验证结果
        self.all_validation_results = []
        self.validation_summary = {}
        
    def validate(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        执行完整的数据验证
        
        Args:
            data: 待验证的数据
            
        Returns:
            Dict[str, Any]: 验证结果和报告
        """
        logger.info(f"开始执行 {self.validation_level.value} 级别的数据验证...")
        
        self.all_validation_results = []
        
        # 1. 完整性验证
        logger.info("执行完整性验证...")
        completeness_results = self.completeness_validator.validate(data)
        self.all_validation_results.extend(completeness_results)
        
        # 2. 一致性验证
        if self.validation_level in [ValidationLevel.STANDARD, ValidationLevel.COMPREHENSIVE, ValidationLevel.STRICT]:
            logger.info("执行一致性验证...")
            consistency_results = self.consistency_validator.validate(data)
            self.all_validation_results.extend(consistency_results)
        
        # 3. 质量验证
        if self.validation_level in [ValidationLevel.COMPREHENSIVE, ValidationLevel.STRICT]:
            logger.info("执行质量验证...")
            quality_results = self.quality_validator.validate(data)
            self.all_validation_results.extend(quality_results)
        
        # 4. 生成验证摘要
        self.validation_summary = self._generate_validation_summary()
        
        # 5. 生成验证报告
        validation_report = self._generate_validation_report(data)
        
        logger.info(f"数据验证完成，总体状态: {self.validation_summary['overall_status']}")
        
        return validation_report
    
    def _generate_validation_summary(self) -> Dict[str, Any]:
        """生成验证摘要"""
        if not self.all_validation_results:
            return {}
        
        total_rules = len(self.all_validation_results)
        passed_rules = sum(1 for r in self.all_validation_results if r.status == ValidationStatus.PASSED)
        warning_rules = sum(1 for r in self.all_validation_results if r.status == ValidationStatus.WARNING)
        failed_rules = sum(1 for r in self.all_validation_results if r.status == ValidationStatus.FAILED)
        skipped_rules = sum(1 for r in self.all_validation_results if r.status == ValidationStatus.SKIPPED)
        
        avg_score = np.mean([r.score for r in self.all_validation_results])
        
        # 确定总体状态
        if failed_rules > 0:
            overall_status = ValidationStatus.FAILED
        elif warning_rules > 0:
            overall_status = ValidationStatus.WARNING
        else:
            overall_status = ValidationStatus.PASSED
        
        return {
            'total_rules': total_rules,
            'passed_rules': passed_rules,
            'warning_rules': warning_rules,
            'failed_rules': failed_rules,
            'skipped_rules': skipped_rules,
            'pass_rate': passed_rules / total_rules if total_rules > 0 else 0,
            'average_score': avg_score,
            'overall_status': overall_status.value,
            'validation_level': self.validation_level.value
        }
    
    def _generate_validation_report(self, data: pd.DataFrame) -> Dict[str, Any]:
        """生成验证报告"""
        report = {
            'validation_metadata': {
                'validation_timestamp': datetime.now().isoformat(),
                'validation_level': self.validation_level.value,
                'data_shape': data.shape,
                'data_columns': list(data.columns)
            },
            'validation_summary': self.validation_summary,
            'detailed_results': [result.to_dict() for result in self.all_validation_results],
            'recommendations': self._generate_recommendations(),
            'data_quality_metrics': self._calculate_quality_metrics(data)
        }
        
        return report
    
    def _generate_recommendations(self) -> List[Dict[str, str]]:
        """生成改进建议"""
        recommendations = []
        
        # 基于验证结果生成建议
        failed_results = [r for r in self.all_validation_results if r.status == ValidationStatus.FAILED]
        warning_results = [r for r in self.all_validation_results if r.status == ValidationStatus.WARNING]
        
        for result in failed_results:
            if 'missing_values' in result.rule_name:
                recommendations.append({
                    'type': 'critical',
                    'category': 'data_completeness',
                    'message': '建议实施数据收集质量控制，减少缺失值',
                    'action': '检查数据收集流程，确保关键字段的完整性'
                })
            elif 'consistency' in result.rule_name:
                recommendations.append({
                    'type': 'critical',
                    'category': 'data_consistency',
                    'message': '建议实施数据验证规则，确保数据一致性',
                    'action': '在数据录入阶段添加验证规则和约束'
                })
        
        for result in warning_results:
            if 'range' in result.rule_name:
                recommendations.append({
                    'type': 'warning',
                    'category': 'data_quality',
                    'message': '建议检查异常值，确认是否为有效数据',
                    'action': '对超出正常范围的数值进行人工审核'
                })
        
        return recommendations
    
    def _calculate_quality_metrics(self, data: pd.DataFrame) -> Dict[str, float]:
        """计算数据质量指标"""
        metrics = {}
        
        # 完整性指标
        total_values = data.size
        non_null_values = data.notna().sum().sum()
        metrics['completeness'] = non_null_values / total_values if total_values > 0 else 0
        
        # 唯一性指标
        if 'student_id' in data.columns:
            unique_students = data['student_id'].nunique()
            total_records = len(data)
            metrics['uniqueness'] = unique_students / total_records if total_records > 0 else 0
        
        # 一致性指标（基于数值范围）
        numeric_data = data.select_dtypes(include=[np.number])
        if len(numeric_data.columns) > 0:
            # 计算标准化后的方差作为一致性指标
            normalized_data = (numeric_data - numeric_data.mean()) / (numeric_data.std() + 1e-8)
            metrics['consistency'] = 1 / (1 + normalized_data.var().mean())
        
        # 准确性指标（基于合理范围）
        accuracy_scores = []
        expected_ranges = getattr(self.consistency_validator, 'expected_ranges', {})
        
        for field, (min_val, max_val) in expected_ranges.items():
            if field in data.columns:
                valid_values = ((data[field] >= min_val) & (data[field] <= max_val)).sum()
                total_values = data[field].notna().sum()
                if total_values > 0:
                    accuracy_scores.append(valid_values / total_values)
        
        metrics['accuracy'] = np.mean(accuracy_scores) if accuracy_scores else 0.8
        
        return metrics
    
    def save_validation_report(self, filepath: Union[str, Path], report: Optional[Dict] = None):
        """保存验证报告到文件"""
        if report is None:
            if not self.all_validation_results:
                raise ValueError("没有验证结果可保存，请先执行验证")
            report = self._generate_validation_report(pd.DataFrame())  # 使用空DataFrame作为占位符
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info(f"验证报告已保存到: {filepath}")

# 便捷函数
def create_data_validator(config: Optional[Dict] = None) -> DataValidator:
    """
    创建数据验证器的便捷函数
    
    Args:
        config: 验证器配置
        
    Returns:
        DataValidator: 配置好的验证器
    """
    default_config = {
        'validation_level': 'standard',
        'completeness': {
            'required_fields': ['student_id', 'math_score', 'reading_score', 'writing_score'],
            'completeness_thresholds': {
                'critical': 0.95,
                'important': 0.85,
                'optional': 0.70
            }
        },
        'consistency': {
            'expected_ranges': {
                'math_score': (0, 100),
                'reading_score': (0, 100),
                'writing_score': (0, 100),
                'attendance_rate': (0, 1),
                'study_time': (0, 16),
                'sleep_hours': (4, 12)
            }
        },
        'quality': {
            'quality_weights': {
                'accuracy': 0.3,
                'completeness': 0.25,
                'consistency': 0.2,
                'uniqueness': 0.15,
                'timeliness': 0.1
            }
        }
    }
    
    if config:
        # 深度合并配置
        for key, value in config.items():
            if key in default_config and isinstance(value, dict):
                default_config[key].update(value)
            else:
                default_config[key] = value
    
    return DataValidator(default_config)

def validate_student_data(data: pd.DataFrame, 
                         config: Optional[Dict] = None) -> Tuple[Dict[str, Any], bool]:
    """
    学生数据验证的便捷函数
    
    Args:
        data: 学生数据
        config: 验证配置
        
    Returns:
        Tuple[Dict[str, Any], bool]: 验证报告和是否通过验证
    """
    validator = create_data_validator(config)
    report = validator.validate(data)
    
    # 判断是否通过验证
    overall_status = report['validation_summary']['overall_status']
    passed = overall_status in ['passed']
    
    return report, passed