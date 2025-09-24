#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
学生情况预测CLI工具
Author: sunsky
Description: 使用训练好的PPO模型为学生提供个性化学习建议
Usage: python student_prediction_cli.py --help
"""

import argparse
import json
import pandas as pd
import numpy as np
import warnings
# 过滤pynvml弃用警告
warnings.filterwarnings("ignore", message=".*pynvml.*deprecated.*")
import torch
import torch.nn as nn
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Any
import sys

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SimplePPONetwork(nn.Module):
    """简化的PPO网络（与训练时的PPOActorCritic架构兼容）"""
    
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        
        # 共享特征提取器（与PPOActorCritic的shared_features对应）
        self.shared_features = nn.Module()
        self.shared_features.input_norm = nn.BatchNorm1d(state_dim)
        self.shared_features.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Actor网络（与PPOActorCritic的actor对应）
        self.actor = nn.Module()
        # 连续动作相关
        self.actor.continuous_log_std = nn.Parameter(torch.zeros(5))  # 5维连续动作
        # 特征提取器
        self.actor.feature_extractor = nn.Module()
        self.actor.feature_extractor.input_norm = nn.BatchNorm1d(state_dim)
        self.actor.feature_extractor.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim)
        )
        # Actor头部
        self.actor.actor_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, hidden_dim // 2)  # 修改为128维输出
        )
        # 连续动作均值
        self.actor.continuous_mean = nn.Linear(hidden_dim // 2, 5)  # 输入改为128维
        # 离散动作头部
        self.actor.discrete_heads = nn.ModuleList([
            nn.Linear(hidden_dim // 2, 4),  # 输入改为128维
            nn.Linear(hidden_dim // 2, 3),  # 输入改为128维
            nn.Linear(hidden_dim // 2, 3),  # 输入改为128维
            nn.Linear(hidden_dim // 2, 2)   # 输入改为128维
        ])
        
        # Critic网络（与PPOActorCritic的critic对应）
        self.critic = nn.Module()
        # 特征提取器
        self.critic.feature_extractor = nn.Module()
        self.critic.feature_extractor.input_norm = nn.BatchNorm1d(state_dim)
        self.critic.feature_extractor.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim)
        )
        # Critic头部
        self.critic.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, hidden_dim // 2)  # 修改为128维输出
        )
        # 价值头部
        self.critic.value_head = nn.Linear(hidden_dim // 2, 1)  # 输入改为128维
    
    def forward(self, state):
        # 设置为评估模式以避免BatchNorm问题
        self.eval()
        
        # 通过actor网络获取动作概率
        features = self.actor.feature_extractor.feature_extractor(state)
        actor_features = self.actor.actor_head(features)
        
        # 获取离散动作logits并转换为概率
        discrete_logits = []
        for head in self.actor.discrete_heads:
            discrete_logits.append(head(actor_features))
        
        # 使用第一个离散动作头的输出作为主要动作概率
        action_probs = torch.softmax(discrete_logits[0], dim=-1)
        
        # 通过critic网络获取价值
        critic_features = self.critic.feature_extractor.feature_extractor(state)
        critic_head_output = self.critic.critic_head(critic_features)
        value = self.critic.value_head(critic_head_output)
        
        return action_probs, value
    
    def predict_action(self, state):
        """预测最佳动作"""
        with torch.no_grad():
            action_probs, value = self.forward(state)
            action = torch.argmax(action_probs, dim=-1)
            confidence = torch.max(action_probs, dim=-1)[0]
            return action.item(), confidence.item(), value.item()

class StudentPredictor:
    """学生情况预测器"""
    
    def __init__(self, model_path: str = None, data_stats_path: str = None):
        """
        初始化预测器
        
        Args:
            model_path: 模型权重文件路径
            data_stats_path: 数据统计信息文件路径（用于标准化）
        """
        self.model = None
        self.data_stats = None
        # 特征列定义（22维特征）
        self.feature_columns = [
            'math_score', 'reading_score', 'writing_score', 'attendance_rate',
            'homework_completion', 'exercise_hours', 'social_time', 'study_time',
            'screen_time', 'health_status', 'sleep_hours', 'sleep_quality',
            'medical_visits', 'parental_education', 'lunch_type', 'day_of_week',
            'week_of_semester', 'bedtime_hour', 'wakeup_hour', 'absence_days',
            'current_gpa', 'semester_progress'
        ]
        
        # 动作映射
        self.action_mapping = {
            0: {
                'name': '增加学习时间',
                'description': '建议增加每日学习时间，制定更详细的学习计划',
                'suggestions': [
                    '每天增加1-2小时的专注学习时间',
                    '制定详细的学习计划和时间表',
                    '使用番茄工作法提高学习效率',
                    '设置学习目标和里程碑'
                ]
            },
            1: {
                'name': '改善睡眠质量',
                'description': '建议调整睡眠时间和质量，保证充足休息',
                'suggestions': [
                    '保持规律的作息时间，每天同一时间睡觉和起床',
                    '睡前1小时避免使用电子设备',
                    '创造良好的睡眠环境（安静、黑暗、凉爽）',
                    '每晚保证7-9小时的睡眠时间'
                ]
            },
            2: {
                'name': '提高出勤率',
                'description': '建议减少缺勤，提高课堂参与度',
                'suggestions': [
                    '设置课程提醒，避免忘记上课时间',
                    '分析缺勤原因，制定针对性解决方案',
                    '积极参与课堂讨论和活动',
                    '与老师和同学保持良好沟通'
                ]
            },
            3: {
                'name': '平衡社交时间',
                'description': '建议合理安排社交和娱乐时间，保持学习生活平衡',
                'suggestions': [
                    '合理安排社交活动，避免过度娱乐',
                    '选择有益的社交活动，如学习小组',
                    '控制屏幕时间，减少无意义的网络浏览',
                    '培养健康的兴趣爱好'
                ]
            }
        }
        
        # 如果提供了模型路径，尝试加载
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
        
        # 如果提供了数据统计路径，尝试加载
        if data_stats_path and Path(data_stats_path).exists():
            self.load_data_stats(data_stats_path)
    
    def load_model(self, model_path: str = None):
        """加载训练好的模型"""
        try:
            # 创建模型实例（使用37维状态空间，与训练时一致）
            self.model = SimplePPONetwork(state_dim=37, action_dim=4, hidden_dim=256)
            
            # 尝试加载权重
            if model_path is not None and Path(model_path).exists():
                # 使用weights_only=False来加载包含自定义类的模型
                checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
                if 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                    logger.info(f"模型权重加载成功: {model_path}")
                else:
                    self.model.load_state_dict(checkpoint)
                    logger.info(f"模型加载成功: {model_path}")
            else:
                if model_path is not None:
                    logger.warning(f"模型文件不存在: {model_path}，使用随机初始化的模型")
                else:
                    logger.info("未指定模型路径，使用随机初始化的模型")
            
            self.model.eval()
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            # 使用随机初始化的模型
            self.model = SimplePPONetwork(state_dim=37, action_dim=4, hidden_dim=256)
            self.model.eval()
            logger.info("使用随机初始化的模型")
    
    def load_data_stats(self, stats_path: str):
        """加载数据统计信息"""
        try:
            with open(stats_path, 'r') as f:
                self.data_stats = json.load(f)
            logger.info(f"数据统计信息加载成功: {stats_path}")
        except Exception as e:
            logger.error(f"数据统计信息加载失败: {e}")
            self.data_stats = None
    
    def preprocess_student_data(self, student_data: Dict[str, Any]) -> torch.Tensor:
        """
        预处理学生数据，扩展到37维以匹配训练时的状态空间
        
        Args:
            student_data: 学生数据字典
            
        Returns:
            标准化后的37维特征张量
        """
        # 确保所有必需的特征都存在
        features = []
        for col in self.feature_columns:
            if col in student_data:
                value = student_data[col]
                
                # 处理分类变量
                if col == 'health_status':
                    health_mapping = {'poor': 0, 'fair': 1, 'good': 2, 'excellent': 3}
                    value = health_mapping.get(value, 1)
                elif col == 'parental_education':
                    edu_mapping = {'high_school': 0, 'bachelor': 1, 'master': 2}
                    value = edu_mapping.get(value, 0)
                elif col == 'lunch_type':
                    lunch_mapping = {'free_reduced': 0, 'standard': 1}
                    value = lunch_mapping.get(value, 1)
                
                features.append(float(value))
            else:
                # 使用默认值
                features.append(0.0)
        
        # 扩展到37维（22维基础特征 + 15维历史特征摘要）
        # 添加历史状态摘要特征（模拟）
        history_features = [
            np.mean(features[:3]),  # 学术表现平均
            np.mean(features[3:5]),  # 学习行为平均
            np.mean(features[5:9]),  # 时间分配平均
            np.mean(features[9:12]), # 健康状态平均
            np.mean(features[12:14]), # 时间特征平均
            np.mean(features[14:17]), # 作息规律平均
            np.mean(features[17:19]), # 家庭背景平均
            np.mean(features[19:22]), # 学期进度平均
            np.std(features[:11]),   # 前11维标准差
            np.std(features[11:22]), # 后11维标准差
            np.max(features[:11]),   # 前11维最大值
            np.min(features[:11]),   # 前11维最小值
            np.max(features[11:22]), # 后11维最大值
            np.min(features[11:22]), # 后11维最小值
            len([f for f in features if f > 0])  # 非零特征数量
        ]
        
        # 合并基础特征和历史特征
        all_features = features + history_features
        
        # 转换为张量
        features_tensor = torch.FloatTensor(all_features).unsqueeze(0)
        
        # 如果有数据统计信息，进行标准化
        if self.data_stats:
            for i, col in enumerate(self.feature_columns):
                if col in self.data_stats and i < len(features):
                    mean = self.data_stats[col]['mean']
                    std = self.data_stats[col]['std']
                    features_tensor[0, i] = (features_tensor[0, i] - mean) / (std + 1e-8)
        
        return features_tensor
    
    def predict(self, student_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        为学生预测最佳学习建议
        
        Args:
            student_data: 学生数据字典
            
        Returns:
            预测结果字典
        """
        if self.model is None:
            self.load_model(None)  # 使用默认模型
        
        # 预处理数据
        features = self.preprocess_student_data(student_data)
        
        # 模型预测
        action, confidence, value = self.model.predict_action(features)
        
        # 获取所有动作的概率分布
        with torch.no_grad():
            action_probs, _ = self.model(features)
            action_probs = action_probs.squeeze().numpy()
        
        # 构建预测结果
        result = {
            'student_info': {
                'current_gpa': student_data.get('current_gpa', 'N/A'),
                'attendance_rate': student_data.get('attendance_rate', 'N/A'),
                'study_time': student_data.get('study_time', 'N/A'),
                'sleep_hours': student_data.get('sleep_hours', 'N/A')
            },
            'prediction': {
                'recommended_action': action,
                'action_name': self.action_mapping[action]['name'],
                'description': self.action_mapping[action]['description'],
                'confidence': confidence,
                'state_value': value
            },
            'detailed_suggestions': self.action_mapping[action]['suggestions'],
            'action_probabilities': {
                self.action_mapping[i]['name']: float(prob) 
                for i, prob in enumerate(action_probs)
            },
            'analysis': self._generate_analysis(student_data, action, confidence, value)
        }
        
        return result
    
    def _generate_analysis(self, student_data: Dict[str, Any], action: int, 
                          confidence: float, value: float) -> Dict[str, str]:
        """生成详细分析"""
        analysis = {}
        
        # 置信度分析
        if confidence > 0.8:
            analysis['confidence_level'] = '高置信度 - 模型对此建议非常确信'
        elif confidence > 0.6:
            analysis['confidence_level'] = '中等置信度 - 建议较为可靠'
        else:
            analysis['confidence_level'] = '低置信度 - 建议仅供参考'
        
        # 状态价值分析
        if value > 0.5:
            analysis['state_assessment'] = '当前学习状态良好，继续保持'
        elif value > 0:
            analysis['state_assessment'] = '学习状态一般，有改进空间'
        else:
            analysis['state_assessment'] = '学习状态需要重点关注和改善'
        
        # 基于学生数据的个性化分析
        gpa = student_data.get('current_gpa', 0)
        attendance = student_data.get('attendance_rate', 0)
        study_time = student_data.get('study_time', 0)
        
        if gpa < 2.5:
            analysis['academic_status'] = '学术表现需要提升，建议加强基础学习'
        elif gpa < 3.5:
            analysis['academic_status'] = '学术表现中等，有进一步提升的潜力'
        else:
            analysis['academic_status'] = '学术表现优秀，继续保持当前学习策略'
        
        if attendance < 0.8:
            analysis['attendance_status'] = '出勤率偏低，这可能影响学习效果'
        else:
            analysis['attendance_status'] = '出勤率良好，保持规律的学习习惯'
        
        return analysis
    
    def batch_predict(self, students_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """批量预测"""
        results = []
        for i, student_data in enumerate(students_data):
            logger.info(f"预测学生 {i+1}/{len(students_data)}")
            result = self.predict(student_data)
            result['student_id'] = student_data.get('student_id', i+1)
            results.append(result)
        return results

def load_student_data_from_csv(csv_path: str, student_id: int = None) -> Dict[str, Any]:
    """从CSV文件加载学生数据"""
    try:
        df = pd.read_csv(csv_path)
        
        if student_id is not None:
            # 加载特定学生的数据
            student_row = df[df['student_id'] == student_id]
            if student_row.empty:
                raise ValueError(f"未找到学生ID {student_id}")
            return student_row.iloc[0].to_dict()
        else:
            # 返回第一个学生的数据作为示例
            return df.iloc[0].to_dict()
            
    except Exception as e:
        logger.error(f"加载CSV数据失败: {e}")
        return {}

def create_sample_student_data() -> Dict[str, Any]:
    """创建示例学生数据"""
    return {
        'student_id': 999,
        'math_score': 75.0,
        'reading_score': 80.0,
        'writing_score': 78.0,
        'attendance_rate': 0.85,
        'homework_completion': 0.90,
        'exercise_hours': 2.5,
        'social_time': 3.0,
        'study_time': 6.0,
        'screen_time': 2.0,
        'health_status': 'good',
        'sleep_hours': 7.5,
        'sleep_quality': 4,
        'medical_visits': 1,
        'parental_education': 'bachelor',
        'lunch_type': 'standard',
        'day_of_week': 3,
        'week_of_semester': 10,
        'bedtime_hour': 23,
        'wakeup_hour': 7,
        'absence_days': 3,
        'current_gpa': 3.2,
        'semester_progress': 0.6
    }

def print_prediction_result(result: Dict[str, Any], detailed: bool = True):
    """打印预测结果"""
    print("\n" + "="*60)
    print("🎓 学生学习建议预测结果")
    print("="*60)
    
    # 学生基本信息
    print("\n📊 学生基本信息:")
    student_info = result['student_info']
    print(f"  当前GPA: {student_info['current_gpa']}")
    print(f"  出勤率: {student_info['attendance_rate']}")
    print(f"  每日学习时间: {student_info['study_time']} 小时")
    print(f"  睡眠时间: {student_info['sleep_hours']} 小时")
    
    # 预测结果
    print("\n🎯 推荐建议:")
    prediction = result['prediction']
    print(f"  建议类型: {prediction['action_name']}")
    print(f"  建议描述: {prediction['description']}")
    print(f"  置信度: {prediction['confidence']:.2%}")
    print(f"  状态评估值: {prediction['state_value']:.3f}")
    
    # 详细建议
    print("\n📝 具体建议:")
    for i, suggestion in enumerate(result['detailed_suggestions'], 1):
        print(f"  {i}. {suggestion}")
    
    if detailed:
        # 所有动作概率
        print("\n📈 所有建议的概率分布:")
        for action_name, prob in result['action_probabilities'].items():
            bar_length = int(prob * 20)  # 20字符长度的进度条
            bar = "█" * bar_length + "░" * (20 - bar_length)
            print(f"  {action_name:<15} {bar} {prob:.2%}")
        
        # 详细分析
        print("\n🔍 详细分析:")
        analysis = result['analysis']
        for key, value in analysis.items():
            print(f"  {key.replace('_', ' ').title()}: {value}")
    
    print("\n" + "="*60)

def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='学生情况预测CLI工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 使用示例数据进行预测
  python student_prediction_cli.py --sample
  
  # 从CSV文件加载特定学生数据
  python student_prediction_cli.py --csv data/processed/student_data_22d.csv --student-id 1
  
  # 交互式输入学生数据
  python student_prediction_cli.py --interactive
  
  # 批量预测所有学生
  python student_prediction_cli.py --csv data/processed/student_data_22d.csv --batch --output results.json
        """
    )
    
    # 数据输入选项
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument('--sample', action='store_true',
                           help='使用示例学生数据')
    data_group.add_argument('--csv', type=str,
                           help='从CSV文件加载学生数据')
    data_group.add_argument('--interactive', action='store_true',
                           help='交互式输入学生数据')
    
    # 其他选项
    parser.add_argument('--student-id', type=int,
                       help='指定学生ID（与--csv一起使用）')
    parser.add_argument('--model', type=str,
                       help='模型权重文件路径')
    parser.add_argument('--stats', type=str,
                       help='数据统计信息文件路径')
    parser.add_argument('--batch', action='store_true',
                       help='批量预测所有学生')
    parser.add_argument('--output', type=str,
                       help='输出文件路径（JSON格式）')
    parser.add_argument('--detailed', action='store_true', default=True,
                       help='显示详细分析结果')
    parser.add_argument('--quiet', action='store_true',
                       help='静默模式，只输出结果')
    
    args = parser.parse_args()
    
    # 设置日志级别
    if args.quiet:
        logging.getLogger().setLevel(logging.WARNING)
    
    # 创建预测器
    predictor = StudentPredictor(model_path=args.model, data_stats_path=args.stats)
    
    try:
        if args.sample:
            # 使用示例数据
            student_data = create_sample_student_data()
            result = predictor.predict(student_data)
            print_prediction_result(result, args.detailed)
            
        elif args.csv:
            if args.batch:
                # 批量预测
                df = pd.read_csv(args.csv)
                students_data = df.to_dict('records')
                results = predictor.batch_predict(students_data)
                
                if args.output:
                    with open(args.output, 'w', encoding='utf-8') as f:
                        json.dump(results, f, indent=2, ensure_ascii=False)
                    print(f"批量预测结果已保存到: {args.output}")
                else:
                    print(f"批量预测完成，共处理 {len(results)} 名学生")
                    for result in results[:3]:  # 只显示前3个结果
                        print_prediction_result(result, False)
                    if len(results) > 3:
                        print(f"... 还有 {len(results) - 3} 个结果未显示")
            else:
                # 单个学生预测
                student_data = load_student_data_from_csv(args.csv, args.student_id)
                if student_data:
                    result = predictor.predict(student_data)
                    print_prediction_result(result, args.detailed)
                else:
                    print("❌ 无法加载学生数据")
                    
        elif args.interactive:
            # 交互式输入
            print("🎓 学生信息交互式输入")
            print("请输入学生的基本信息（按回车使用默认值）:")
            
            student_data = {}
            
            # 关键特征的交互式输入
            key_features = {
                'math_score': ('数学成绩 (0-100)', 75.0),
                'reading_score': ('阅读成绩 (0-100)', 75.0),
                'writing_score': ('写作成绩 (0-100)', 75.0),
                'current_gpa': ('当前GPA (0-4)', 3.0),
                'attendance_rate': ('出勤率 (0-1)', 0.85),
                'study_time': ('每日学习时间 (小时)', 6.0),
                'sleep_hours': ('睡眠时间 (小时)', 8.0),
                'homework_completion': ('作业完成率 (0-1)', 0.9),
                'health_status': ('健康状况 (poor/fair/good/excellent)', 'good'),
                'parental_education': ('父母教育水平 (high_school/bachelor/master)', 'bachelor')
            }
            
            for key, (prompt, default) in key_features.items():
                try:
                    user_input = input(f"{prompt} [默认: {default}]: ").strip()
                    if user_input:
                        if isinstance(default, str):
                            student_data[key] = user_input
                        else:
                            student_data[key] = float(user_input)
                    else:
                        student_data[key] = default
                except ValueError:
                    print(f"输入格式错误，使用默认值: {default}")
                    student_data[key] = default
            
            # 使用默认值填充其他特征
            sample_data = create_sample_student_data()
            for key, value in sample_data.items():
                if key not in student_data:
                    student_data[key] = value
            
            result = predictor.predict(student_data)
            print_prediction_result(result, args.detailed)
        
        # 保存单个预测结果
        if args.output and not args.batch:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"\n预测结果已保存到: {args.output}")
            
    except KeyboardInterrupt:
        print("\n\n用户中断操作")
        sys.exit(0)
    except Exception as e:
        logger.error(f"预测过程中出现错误: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()