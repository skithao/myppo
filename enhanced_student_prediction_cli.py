#!/usr/bin/env python3
"""
增强版学生预测CLI工具 - 兼容置信度优化模型
Author: sunsky
Date: 2025-09-24
Experiment ID: PPO-Enhanced-Prediction-CLI-20250924

支持加载置信度优化后的增强PPO模型，提供高置信度学习建议预测
"""

import os
import sys
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings("ignore")
# 过滤pynvml相关警告
warnings.filterwarnings("ignore", message=".*pynvml.*deprecated.*")
warnings.filterwarnings("ignore", message=".*pynvml.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, module=".*pynvml.*")
warnings.filterwarnings("ignore", category=FutureWarning, module=".*pynvml.*")
# 过滤NVIDIA相关警告
warnings.filterwarnings("ignore", message=".*NVIDIA.*")
warnings.filterwarnings("ignore", message=".*nvml.*")

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EnhancedPPONetwork(nn.Module):
    """
    增强版PPO网络架构 - 与置信度优化模型完全兼容
    
    关键特性：
    1. 多头注意力机制
    2. 残差连接
    3. LayerNorm标准化
    4. 置信度预测头
    """
    
    def __init__(self, state_dim=37, action_dim=4, hidden_dim=512):
        super().__init__()
        
        # 输入标准化层
        self.input_norm = nn.LayerNorm(state_dim)
        
        # 增强特征提取器
        self.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        
        # 自注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # 残差连接
        self.residual_proj = nn.Linear(state_dim, hidden_dim)
        
        # Actor网络（策略网络）
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim // 4, action_dim)
        )
        
        # Critic网络（价值网络）
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim // 4, 1)
        )
        
        # 置信度预测头
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()  # 输出0-1之间的置信度
        )
    
    def forward(self, state):
        """前向传播"""
        # 设置为评估模式
        self.eval()
        
        # 输入标准化
        x = self.input_norm(state)
        
        # 特征提取
        features = self.feature_extractor(x)
        
        # 自注意力机制
        attn_features, _ = self.attention(
            features.unsqueeze(1), 
            features.unsqueeze(1), 
            features.unsqueeze(1)
        )
        attn_features = attn_features.squeeze(1)
        
        # 残差连接
        residual = self.residual_proj(x)
        enhanced_features = attn_features + residual
        
        # 策略和价值输出
        action_logits = self.actor(enhanced_features)
        action_probs = torch.softmax(action_logits, dim=-1)
        state_value = self.critic(enhanced_features)
        confidence = self.confidence_head(enhanced_features)
        
        return action_probs, state_value, confidence, action_logits
    
    def predict_action(self, state):
        """预测最佳动作"""
        with torch.no_grad():
            action_probs, state_value, confidence, _ = self.forward(state)
            action = torch.argmax(action_probs, dim=-1)
            max_confidence = torch.max(action_probs, dim=-1)[0]
            # 使用专用置信度头的输出
            actual_confidence = confidence.squeeze()
            return action.item(), actual_confidence.item(), state_value.item()

class EnhancedStudentPredictor:
    """增强版学生情况预测器"""
    
    def __init__(self, model_path: str = None, data_stats_path: str = None):
        """
        初始化预测器
        
        Args:
            model_path: 模型权重文件路径
            data_stats_path: 数据统计信息文件路径（用于标准化）
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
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
                    '建立规律的作息时间',
                    '睡前1小时避免使用电子设备',
                    '创造良好的睡眠环境',
                    '适当进行放松活动'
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
                'description': '建议合理安排社交和娱乐时间',
                'suggestions': [
                    '合理安排社交活动，避免过度娱乐',
                    '选择有益的社交活动',
                    '学会拒绝不必要的社交邀请',
                    '培养健康的兴趣爱好'
                ]
            }
        }
        
        # 加载模型和数据统计
        self.load_model(model_path)
        if data_stats_path:
            self.load_data_stats(data_stats_path)
    
    def load_model(self, model_path: str = None):
        """加载训练好的增强模型"""
        try:
            # 创建增强模型实例（使用37维状态空间）
            self.model = EnhancedPPONetwork(state_dim=37, action_dim=4, hidden_dim=512)
            self.model.to(self.device)
            
            # 尝试加载权重
            if model_path is not None and Path(model_path).exists():
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
                
                # 处理不同的保存格式
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                    logger.info(f"加载检查点，最佳置信度: {checkpoint.get('best_confidence', 'N/A')}")
                else:
                    state_dict = checkpoint
                
                # 加载状态字典
                self.model.load_state_dict(state_dict, strict=False)
                logger.info(f"✅ 增强模型权重加载成功: {model_path}")
                
                # 显示模型信息
                if 'best_confidence' in checkpoint:
                    logger.info(f"📊 模型置信度: {checkpoint['best_confidence']:.1%}")
                if 'episode' in checkpoint:
                    logger.info(f"🎯 训练轮数: {checkpoint['episode']}")
                    
            else:
                if model_path is not None:
                    logger.warning(f"⚠️  模型文件不存在: {model_path}，使用随机初始化的增强模型")
                else:
                    logger.info("📝 未指定模型路径，使用随机初始化的增强模型")
            
            self.model.eval()
            
        except Exception as e:
            logger.error(f"❌ 模型加载失败: {e}")
            # 使用随机初始化的增强模型
            self.model = EnhancedPPONetwork(state_dim=37, action_dim=4, hidden_dim=512)
            self.model.to(self.device)
            self.model.eval()
            logger.info("🔄 使用随机初始化的增强模型")
    
    def load_data_stats(self, stats_path: str):
        """加载数据统计信息"""
        try:
            with open(stats_path, 'r') as f:
                self.data_stats = json.load(f)
            logger.info(f"数据统计信息加载成功: {stats_path}")
        except Exception as e:
            logger.warning(f"数据统计信息加载失败: {e}")
    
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
            np.mean(features[:3]),    # 学术表现平均
            np.mean(features[3:5]),   # 学习行为平均
            np.mean(features[5:9]),   # 时间分配平均
            np.mean(features[9:12]),  # 健康状态平均
            np.mean(features[12:14]), # 时间特征平均
            np.mean(features[14:17]), # 作息规律平均
            np.mean(features[17:19]), # 家庭背景平均
            np.mean(features[19:22]), # 学期进度平均
            np.std(features[:11]),    # 前11维标准差
            np.std(features[11:22]),  # 后11维标准差
            np.max(features[:11]),    # 前11维最大值
            np.min(features[:11]),    # 前11维最小值
            np.max(features[11:22]),  # 后11维最大值
            np.min(features[11:22]),  # 后11维最小值
            len([f for f in features if f > 0])  # 非零特征数量
        ]
        
        # 合并基础特征和历史特征
        all_features = features + history_features
        
        # 转换为张量
        features_tensor = torch.FloatTensor(all_features).unsqueeze(0).to(self.device)
        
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
        预测学生学习建议
        
        Args:
            student_data: 学生数据字典
            
        Returns:
            预测结果字典
        """
        # 预处理数据
        state_tensor = self.preprocess_student_data(student_data)
        
        # 模型预测
        action, confidence, value = self.model.predict_action(state_tensor)
        
        # 获取所有动作的概率分布
        with torch.no_grad():
            action_probs, _, model_confidence, _ = self.model(state_tensor)
            all_probs = action_probs.cpu().numpy().flatten()
        
        # 构建结果
        action_info = self.action_mapping[action]
        
        # 生成详细分析
        analysis = self._generate_analysis(student_data, action, confidence, value)
        
        return {
            'student_info': {
                'current_gpa': student_data.get('current_gpa', 0.0),
                'attendance_rate': student_data.get('attendance_rate', 0.0),
                'study_time': student_data.get('study_time', 0.0),
                'sleep_hours': student_data.get('sleep_hours', 0.0)
            },
            'recommendation': {
                'action': action,
                'action_name': action_info['name'],
                'description': action_info['description'],
                'confidence': confidence,
                'state_value': value
            },
            'suggestions': action_info['suggestions'],
            'probability_distribution': {
                '增加学习时间': all_probs[0],
                '改善睡眠质量': all_probs[1],
                '提高出勤率': all_probs[2],
                '平衡社交时间': all_probs[3]
            },
            'analysis': analysis
        }
    
    def _generate_analysis(self, student_data: Dict[str, Any], action: int, 
                          confidence: float, value: float) -> Dict[str, str]:
        """生成详细分析"""
        # 置信度等级
        if confidence >= 0.8:
            confidence_level = "高置信度 - 强烈推荐执行"
        elif confidence >= 0.6:
            confidence_level = "中等置信度 - 建议考虑执行"
        else:
            confidence_level = "低置信度 - 建议仅供参考"
        
        # 状态评估
        if value > 0:
            state_assessment = "当前学习状态良好，继续保持"
        elif value > -2:
            state_assessment = "学习状态一般，有改进空间"
        else:
            state_assessment = "学习状态需要重点关注和改善"
        
        # 学术状态
        gpa = student_data.get('current_gpa', 0.0)
        if gpa >= 3.5:
            academic_status = "学术表现优秀，继续保持"
        elif gpa >= 3.0:
            academic_status = "学术表现中等，有进一步提升的潜力"
        else:
            academic_status = "学术表现需要提升，建议加强基础学习"
        
        # 出勤状态
        attendance = student_data.get('attendance_rate', 0.0)
        if attendance >= 0.9:
            attendance_status = "出勤率优秀，保持良好的学习习惯"
        elif attendance >= 0.8:
            attendance_status = "出勤率良好，可以进一步提升"
        else:
            attendance_status = "出勤率偏低，这可能影响学习效果"
        
        return {
            'confidence_level': confidence_level,
            'state_assessment': state_assessment,
            'academic_status': academic_status,
            'attendance_status': attendance_status
        }

def load_student_data_from_csv(csv_path: str, student_id: int = None) -> Dict[str, Any]:
    """从CSV文件加载学生数据"""
    try:
        df = pd.read_csv(csv_path)
        
        if student_id is not None:
            student_row = df[df['student_id'] == student_id]
            if student_row.empty:
                raise ValueError(f"未找到学生ID {student_id}")
            return student_row.iloc[0].to_dict()
        else:
            # 返回第一个学生的数据
            return df.iloc[0].to_dict()
            
    except Exception as e:
        logger.error(f"加载学生数据失败: {e}")
        return create_sample_student_data()

def create_sample_student_data() -> Dict[str, Any]:
    """创建示例学生数据"""
    return {
        'student_id': 999,
        'math_score': 85.5,
        'reading_score': 78.2,
        'writing_score': 82.1,
        'attendance_rate': 0.75,
        'homework_completion': 0.85,
        'exercise_hours': 3.5,
        'social_time': 4.2,
        'study_time': 6.5,
        'screen_time': 5.8,
        'health_status': 'good',
        'sleep_hours': 7.2,
        'sleep_quality': 3.8,
        'medical_visits': 2,
        'parental_education': 'bachelor',
        'lunch_type': 'standard',
        'day_of_week': 3,
        'week_of_semester': 8,
        'bedtime_hour': 23,
        'wakeup_hour': 7,
        'absence_days': 5,
        'current_gpa': 3.2,
        'semester_progress': 0.6
    }

def print_prediction_result(result: Dict[str, Any], detailed: bool = True):
    """打印预测结果"""
    print("\n" + "="*60)
    print("🎓 增强版学生学习建议预测结果")
    print("="*60)
    
    # 学生基本信息
    info = result['student_info']
    print(f"\n📊 学生基本信息:")
    print(f"  当前GPA: {info['current_gpa']}")
    print(f"  出勤率: {info['attendance_rate']}")
    print(f"  每日学习时间: {info['study_time']} 小时")
    print(f"  睡眠时间: {info['sleep_hours']} 小时")
    
    # 推荐建议
    rec = result['recommendation']
    print(f"\n🎯 推荐建议:")
    print(f"  建议类型: {rec['action_name']}")
    print(f"  建议描述: {rec['description']}")
    print(f"  置信度: {rec['confidence']:.1%} ⭐")
    print(f"  状态评估值: {rec['state_value']:.3f}")
    
    # 具体建议
    print(f"\n📝 具体建议:")
    for i, suggestion in enumerate(result['suggestions'], 1):
        print(f"  {i}. {suggestion}")
    
    # 概率分布
    print(f"\n📈 所有建议的概率分布:")
    probs = result['probability_distribution']
    for action_name, prob in probs.items():
        bar_length = int(prob * 20)
        bar = "█" * bar_length + "░" * (20 - bar_length)
        print(f"  {action_name:<12} {bar} {prob:.1%}")
    
    # 详细分析
    if detailed:
        analysis = result['analysis']
        print(f"\n🔍 详细分析:")
        print(f"  Confidence Level: {analysis['confidence_level']}")
        print(f"  State Assessment: {analysis['state_assessment']}")
        print(f"  Academic Status: {analysis['academic_status']}")
        print(f"  Attendance Status: {analysis['attendance_status']}")
    
    print("\n" + "="*60)

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='增强版学生学习建议预测工具')
    parser.add_argument('--csv', type=str, help='学生数据CSV文件路径')
    parser.add_argument('--student-id', type=int, help='指定学生ID')
    parser.add_argument('--model', type=str, help='模型权重文件路径')
    parser.add_argument('--stats', type=str, help='数据统计文件路径')
    parser.add_argument('--sample', action='store_true', help='使用示例数据')
    parser.add_argument('--batch', action='store_true', help='批量预测所有学生')
    parser.add_argument('--output', type=str, help='批量预测结果输出文件')
    parser.add_argument('--interactive', action='store_true', help='交互式输入模式')
    
    args = parser.parse_args()
    
    # 创建预测器
    predictor = EnhancedStudentPredictor(
        model_path=args.model,
        data_stats_path=args.stats
    )
    
    if args.interactive:
        # 交互式模式
        print("🎯 进入交互式预测模式")
        print("请输入学生信息（输入 'quit' 退出）:")
        
        while True:
            try:
                student_id = input("\n学生ID: ")
                if student_id.lower() == 'quit':
                    break
                
                gpa = float(input("当前GPA (0-4): "))
                attendance = float(input("出勤率 (0-1): "))
                study_time = float(input("每日学习时间 (小时): "))
                sleep_hours = float(input("睡眠时间 (小时): "))
                
                student_data = create_sample_student_data()
                student_data.update({
                    'student_id': int(student_id),
                    'current_gpa': gpa,
                    'attendance_rate': attendance,
                    'study_time': study_time,
                    'sleep_hours': sleep_hours
                })
                
                result = predictor.predict(student_data)
                print_prediction_result(result)
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"❌ 输入错误: {e}")
    
    elif args.sample:
        # 使用示例数据
        student_data = create_sample_student_data()
        result = predictor.predict(student_data)
        print_prediction_result(result)
    
    elif args.batch and args.csv:
        # 批量预测模式
        try:
            df = pd.read_csv(args.csv)
            results = []
            
            print(f"🔄 开始批量预测 {len(df)} 名学生...")
            
            for idx, row in df.iterrows():
                student_data = row.to_dict()
                result = predictor.predict(student_data)
                results.append({
                    'student_id': student_data.get('student_id', idx),
                    'recommendation': result['recommendation']['action_name'],
                    'confidence': result['recommendation']['confidence'],
                    'state_value': result['recommendation']['state_value']
                })
                
                if (idx + 1) % 10 == 0:
                    print(f"  已完成 {idx + 1}/{len(df)} 名学生")
            
            # 保存结果
            output_file = args.output or 'enhanced_batch_prediction_results.json'
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            print(f"✅ 批量预测完成，结果已保存到: {output_file}")
            
            # 显示统计信息
            high_confidence_count = sum(1 for r in results if r['confidence'] >= 0.8)
            print(f"📊 统计信息:")
            print(f"  总学生数: {len(results)}")
            print(f"  高置信度预测 (≥80%): {high_confidence_count} ({high_confidence_count/len(results):.1%})")
            
        except Exception as e:
            logger.error(f"批量预测失败: {e}")
    
    elif args.csv:
        # 单个学生预测
        student_data = load_student_data_from_csv(args.csv, args.student_id)
        result = predictor.predict(student_data)
        print_prediction_result(result)
    
    else:
        # 默认使用示例数据
        print("📝 使用示例数据进行预测演示")
        student_data = create_sample_student_data()
        result = predictor.predict(student_data)
        print_prediction_result(result)

if __name__ == "__main__":
    main()