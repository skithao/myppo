"""
数据加载器模块
Author: sunsky

功能:
- 加载CSV格式的学生数据
- 支持多种数据格式
- 数据验证和错误处理
- 批量数据加载

TODO: 
- 支持更多数据格式 (JSON, Excel)
- 添加数据缓存机制
- 实现增量数据加载
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
import logging
from abc import ABC, abstractmethod

# 配置日志
logger = logging.getLogger(__name__)

class BaseDataLoader(ABC):
    """数据加载器基类"""
    
    def __init__(self, data_path: Union[str, Path]):
        """
        初始化数据加载器
        
        Args:
            data_path: 数据文件路径
        """
        self.data_path = Path(data_path)
        self.data = None
        self.metadata = {}
        
    @abstractmethod
    def load(self) -> pd.DataFrame:
        """加载数据的抽象方法"""
        pass
    
    def validate_path(self) -> bool:
        """验证数据路径是否存在"""
        if not self.data_path.exists():
            logger.error(f"数据文件不存在: {self.data_path}")
            return False
        return True
    
    def get_metadata(self) -> Dict:
        """获取数据元信息"""
        return self.metadata

class DataLoader(BaseDataLoader):
    """通用数据加载器"""
    
    def __init__(self, 
                 data_path: Union[str, Path],
                 file_format: str = "csv",
                 encoding: str = "utf-8",
                 **kwargs):
        """
        初始化通用数据加载器
        
        Args:
            data_path: 数据文件路径
            file_format: 文件格式 (csv, json, excel)
            encoding: 文件编码
            **kwargs: 其他参数传递给pandas读取函数
        """
        super().__init__(data_path)
        self.file_format = file_format.lower()
        self.encoding = encoding
        self.load_kwargs = kwargs
        
    def load(self) -> pd.DataFrame:
        """
        加载数据文件
        
        Returns:
            pd.DataFrame: 加载的数据
            
        Raises:
            FileNotFoundError: 文件不存在
            ValueError: 不支持的文件格式
            Exception: 数据加载失败
        """
        if not self.validate_path():
            raise FileNotFoundError(f"数据文件不存在: {self.data_path}")
        
        try:
            logger.info(f"开始加载数据: {self.data_path}")
            
            # 根据文件格式选择加载方法
            if self.file_format == "csv":
                self.data = pd.read_csv(
                    self.data_path, 
                    encoding=self.encoding,
                    **self.load_kwargs
                )
            elif self.file_format == "json":
                self.data = pd.read_json(
                    self.data_path,
                    encoding=self.encoding,
                    **self.load_kwargs
                )
            elif self.file_format in ["excel", "xlsx", "xls"]:
                self.data = pd.read_excel(
                    self.data_path,
                    **self.load_kwargs
                )
            else:
                raise ValueError(f"不支持的文件格式: {self.file_format}")
            
            # 更新元信息
            self._update_metadata()
            
            logger.info(f"数据加载成功: {self.data.shape[0]} 行, {self.data.shape[1]} 列")
            return self.data
            
        except Exception as e:
            logger.error(f"数据加载失败: {e}")
            raise
    
    def _update_metadata(self):
        """更新数据元信息"""
        if self.data is not None:
            self.metadata = {
                "file_path": str(self.data_path),
                "file_format": self.file_format,
                "shape": self.data.shape,
                "columns": list(self.data.columns),
                "dtypes": self.data.dtypes.to_dict(),
                "memory_usage": self.data.memory_usage(deep=True).sum(),
                "null_counts": self.data.isnull().sum().to_dict(),
                "file_size": self.data_path.stat().st_size if self.data_path.exists() else 0
            }

class StudentDataLoader(DataLoader):
    """学生数据专用加载器"""
    
    # 预期的学生数据列名映射
    COLUMN_MAPPING = {
        # 基本信息
        "student_id": ["student_id", "id", "学生ID", "学号"],
        "name": ["name", "student_name", "姓名", "学生姓名"],
        "age": ["age", "年龄"],
        "gender": ["gender", "sex", "性别"],
        "grade": ["grade", "class", "年级", "班级"],
        
        # 学习数据
        "study_time": ["study_time", "学习时间", "daily_study_hours"],
        "homework_time": ["homework_time", "作业时间", "homework_hours"],
        "class_attendance": ["attendance", "出勤率", "class_attendance"],
        "participation": ["participation", "参与度", "class_participation"],
        
        # 成绩数据
        "math_score": ["math", "math_score", "数学成绩", "数学"],
        "chinese_score": ["chinese", "chinese_score", "语文成绩", "语文"],
        "english_score": ["english", "english_score", "英语成绩", "英语"],
        "science_score": ["science", "science_score", "科学成绩", "理科"],
        "total_score": ["total_score", "总分", "total"],
        
        # 行为数据
        "online_time": ["online_time", "在线时间", "screen_time"],
        "exercise_time": ["exercise_time", "运动时间", "physical_activity"],
        "sleep_hours": ["sleep_hours", "睡眠时间", "sleep_duration"],
        "social_activity": ["social_activity", "社交活动", "social_time"],
        
        # 心理健康
        "stress_level": ["stress_level", "压力水平", "stress"],
        "motivation": ["motivation", "学习动机", "learning_motivation"],
        "satisfaction": ["satisfaction", "满意度", "life_satisfaction"],
        "confidence": ["confidence", "自信心", "self_confidence"]
    }
    
    def __init__(self, 
                 data_path: Union[str, Path],
                 student_id: Optional[str] = None,
                 auto_map_columns: bool = True,
                 **kwargs):
        """
        初始化学生数据加载器
        
        Args:
            data_path: 数据文件路径
            student_id: 学生标识符
            auto_map_columns: 是否自动映射列名
            **kwargs: 其他参数
        """
        super().__init__(data_path, **kwargs)
        self.student_id = student_id or self._extract_student_id_from_path()
        self.auto_map_columns = auto_map_columns
        self.column_mapping = {}
        
    def _extract_student_id_from_path(self) -> str:
        """从文件路径提取学生ID"""
        # 从文件名中提取学生ID，如 "student_1.csv" -> "student_1"
        filename = self.data_path.stem
        if "student" in filename.lower():
            return filename
        return f"student_{hash(str(self.data_path)) % 1000}"
    
    def load(self) -> pd.DataFrame:
        """
        加载学生数据并进行预处理
        
        Returns:
            pd.DataFrame: 处理后的学生数据
        """
        # 调用父类加载方法
        data = super().load()
        
        # 自动映射列名
        if self.auto_map_columns:
            data = self._map_columns(data)
        
        # 添加学生ID列
        if "student_id" not in data.columns:
            data["student_id"] = range(1, len(data) + 1)
        
        # 数据类型转换
        data = self._convert_dtypes(data)
        
        # 基础数据验证
        self._validate_student_data(data)
        
        self.data = data
        self._update_metadata()
        
        return data
    
    def _map_columns(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        自动映射列名到标准格式
        
        Args:
            data: 原始数据
            
        Returns:
            pd.DataFrame: 映射后的数据
        """
        logger.info("开始自动映射列名...")
        
        # 创建反向映射字典
        reverse_mapping = {}
        for standard_name, possible_names in self.COLUMN_MAPPING.items():
            for possible_name in possible_names:
                reverse_mapping[possible_name.lower()] = standard_name
        
        # 映射列名
        new_columns = {}
        for col in data.columns:
            col_lower = col.lower().strip()
            if col_lower in reverse_mapping:
                standard_name = reverse_mapping[col_lower]
                new_columns[col] = standard_name
                self.column_mapping[col] = standard_name
                logger.debug(f"映射列名: {col} -> {standard_name}")
        
        # 重命名列
        if new_columns:
            data = data.rename(columns=new_columns)
            logger.info(f"成功映射 {len(new_columns)} 个列名")
        
        return data
    
    def _convert_dtypes(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        转换数据类型
        
        Args:
            data: 输入数据
            
        Returns:
            pd.DataFrame: 类型转换后的数据
        """
        logger.info("开始数据类型转换...")
        
        # 数值型列
        numeric_columns = [
            "age", "study_time", "homework_time", "class_attendance", "participation",
            "math_score", "chinese_score", "english_score", "science_score", "total_score",
            "online_time", "exercise_time", "sleep_hours", "social_activity",
            "stress_level", "motivation", "satisfaction", "confidence"
        ]
        
        # 分类型列
        categorical_columns = ["gender", "grade"]
        
        # 转换数值型列
        for col in numeric_columns:
            if col in data.columns:
                try:
                    data[col] = pd.to_numeric(data[col], errors='coerce')
                except Exception as e:
                    logger.warning(f"列 {col} 数值转换失败: {e}")
        
        # 转换分类型列
        for col in categorical_columns:
            if col in data.columns:
                try:
                    data[col] = data[col].astype('category')
                except Exception as e:
                    logger.warning(f"列 {col} 分类转换失败: {e}")
        
        return data
    
    def _validate_student_data(self, data: pd.DataFrame):
        """
        验证学生数据的基本要求
        
        Args:
            data: 学生数据
            
        Raises:
            ValueError: 数据验证失败
        """
        logger.info("开始验证学生数据...")
        
        # 检查必需列
        required_columns = ["student_id"]
        missing_columns = [col for col in required_columns if col not in data.columns]
        if missing_columns:
            raise ValueError(f"缺少必需列: {missing_columns}")
        
        # 检查数据行数
        if len(data) == 0:
            raise ValueError("数据为空")
        
        # 检查重复的学生ID
        if data["student_id"].duplicated().any():
            logger.warning("发现重复的学生ID")
        
        logger.info("学生数据验证通过")

class MultiStudentDataLoader:
    """多学生数据批量加载器"""
    
    def __init__(self, 
                 data_paths: Dict[str, Union[str, Path]],
                 **loader_kwargs):
        """
        初始化多学生数据加载器
        
        Args:
            data_paths: 学生数据路径字典 {student_id: path}
            **loader_kwargs: 传递给StudentDataLoader的参数
        """
        self.data_paths = {k: Path(v) for k, v in data_paths.items()}
        self.loader_kwargs = loader_kwargs
        self.loaders = {}
        self.data = {}
        
    def load_all(self) -> Dict[str, pd.DataFrame]:
        """
        加载所有学生数据
        
        Returns:
            Dict[str, pd.DataFrame]: 学生数据字典
        """
        logger.info(f"开始加载 {len(self.data_paths)} 个学生数据文件...")
        
        for student_id, data_path in self.data_paths.items():
            try:
                logger.info(f"加载学生数据: {student_id}")
                
                # 创建加载器
                loader = StudentDataLoader(
                    data_path, 
                    student_id=student_id,
                    **self.loader_kwargs
                )
                
                # 加载数据
                data = loader.load()
                
                # 存储结果
                self.loaders[student_id] = loader
                self.data[student_id] = data
                
                logger.info(f"学生 {student_id} 数据加载成功: {data.shape}")
                
            except Exception as e:
                logger.error(f"学生 {student_id} 数据加载失败: {e}")
                # 可以选择跳过失败的文件或抛出异常
                continue
        
        logger.info(f"成功加载 {len(self.data)} 个学生数据文件")
        return self.data
    
    def get_combined_data(self) -> pd.DataFrame:
        """
        获取合并后的所有学生数据
        
        Returns:
            pd.DataFrame: 合并的数据
        """
        if not self.data:
            self.load_all()
        
        if not self.data:
            raise ValueError("没有成功加载任何学生数据")
        
        # 合并所有数据
        combined_data = pd.concat(
            list(self.data.values()), 
            ignore_index=True
        )
        
        logger.info(f"合并数据形状: {combined_data.shape}")
        return combined_data
    
    def get_metadata_summary(self) -> Dict:
        """
        获取所有数据的元信息摘要
        
        Returns:
            Dict: 元信息摘要
        """
        if not self.loaders:
            return {}
        
        summary = {
            "total_students": len(self.loaders),
            "total_records": sum(loader.data.shape[0] for loader in self.loaders.values()),
            "students": {}
        }
        
        for student_id, loader in self.loaders.items():
            summary["students"][student_id] = loader.get_metadata()
        
        return summary

# 便捷函数
def load_student_data(data_path: Union[str, Path], **kwargs) -> pd.DataFrame:
    """
    便捷函数：加载单个学生数据
    
    Args:
        data_path: 数据文件路径
        **kwargs: 其他参数
        
    Returns:
        pd.DataFrame: 学生数据
    """
    loader = StudentDataLoader(data_path, **kwargs)
    return loader.load()

def load_multiple_students(data_paths: Dict[str, Union[str, Path]], **kwargs) -> Dict[str, pd.DataFrame]:
    """
    便捷函数：加载多个学生数据
    
    Args:
        data_paths: 数据路径字典
        **kwargs: 其他参数
        
    Returns:
        Dict[str, pd.DataFrame]: 学生数据字典
    """
    loader = MultiStudentDataLoader(data_paths, **kwargs)
    return loader.load_all()