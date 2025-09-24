"""
PPO训练工具函数

提供PPO算法训练过程中的核心工具函数，包括GAE计算、优势标准化、梯度裁剪和数值稳定性检查。
所有函数都经过优化以确保数值稳定性和计算效率。

Author: sunsky
功能: PPO训练的核心工具函数集合
TODO: 添加分布式训练工具，实现自适应学习率调度
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional, Dict, Any, List, Union
import logging
import warnings


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    normalize: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算广义优势估计(Generalized Advantage Estimation, GAE)
    
    GAE公式: A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
    其中 δ_t = r_t + γV(s_{t+1}) - V(s_t)
    
    Args:
        rewards: 奖励序列 [T]
        values: 价值估计序列 [T+1] (包含最后一个状态的价值)
        dones: 终止标志序列 [T]
        gamma: 折扣因子
        gae_lambda: GAE参数λ
        normalize: 是否标准化优势函数
        
    Returns:
        (advantages, returns): 优势函数和回报
    """
    device = rewards.device
    T = len(rewards)
    
    # 确保values长度正确
    if len(values) == T:
        # 如果values长度等于T，添加一个零值作为最后状态的价值
        values = torch.cat([values, torch.zeros(1, device=device)])
    elif len(values) != T + 1:
        raise ValueError(f"values长度应为{T+1}或{T}，实际为{len(values)}")
    
    # 计算TD误差 δ_t = r_t + γV(s_{t+1})(1-done_t) - V(s_t)
    next_values = values[1:]
    current_values = values[:-1]
    
    deltas = rewards + gamma * next_values * (1 - dones.float()) - current_values
    
    # 计算GAE优势函数
    advantages = torch.zeros_like(rewards, device=device)
    gae = 0
    
    # 从后往前计算GAE
    for t in reversed(range(T)):
        gae = deltas[t] + gamma * gae_lambda * (1 - dones[t].float()) * gae
        advantages[t] = gae
    
    # 计算回报 R_t = A_t + V(s_t)
    returns = advantages + current_values
    
    # 标准化优势函数
    if normalize and len(advantages) > 1:
        advantages = normalize_advantages(advantages)
    
    return advantages, returns


def normalize_advantages(advantages: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    标准化优势函数
    
    Args:
        advantages: 优势函数
        eps: 数值稳定性常数
        
    Returns:
        标准化后的优势函数
    """
    if len(advantages) <= 1:
        return advantages
    
    mean = advantages.mean()
    std = advantages.std()
    
    # 避免除零
    if std < eps:
        return advantages - mean
    
    return (advantages - mean) / (std + eps)


def compute_returns(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    use_gae: bool = False,
    gae_lambda: float = 0.95
) -> torch.Tensor:
    """
    计算折扣回报
    
    Args:
        rewards: 奖励序列
        values: 价值估计序列
        dones: 终止标志序列
        gamma: 折扣因子
        use_gae: 是否使用GAE
        gae_lambda: GAE参数
        
    Returns:
        折扣回报
    """
    if use_gae:
        advantages, returns = compute_gae(rewards, values, dones, gamma, gae_lambda)
        return returns
    else:
        # 简单的折扣回报计算
        T = len(rewards)
        returns = torch.zeros_like(rewards)
        
        running_return = 0
        for t in reversed(range(T)):
            if dones[t]:
                running_return = 0
            running_return = rewards[t] + gamma * running_return
            returns[t] = running_return
        
        return returns


def clip_grad_norm(
    parameters: Union[torch.Tensor, List[torch.Tensor]],
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False
) -> float:
    """
    梯度范数裁剪
    
    Args:
        parameters: 参数或参数列表
        max_norm: 最大梯度范数
        norm_type: 范数类型
        error_if_nonfinite: 遇到非有限梯度时是否报错
        
    Returns:
        裁剪前的梯度范数
    """
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    
    # 过滤出有梯度的参数
    parameters = [p for p in parameters if p.grad is not None]
    
    if len(parameters) == 0:
        return 0.0
    
    # 计算总梯度范数
    device = parameters[0].grad.device
    
    if norm_type == float('inf'):
        total_norm = max(p.grad.detach().abs().max() for p in parameters)
    else:
        total_norm = torch.norm(
            torch.stack([torch.norm(p.grad.detach(), norm_type) for p in parameters]),
            norm_type
        )
    
    # 检查非有限值
    if error_if_nonfinite and not torch.isfinite(total_norm):
        raise RuntimeError(f"梯度范数为非有限值: {total_norm}")
    
    # 裁剪梯度
    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1:
        for p in parameters:
            p.grad.detach().mul_(clip_coef)
    
    return float(total_norm)


def check_numerical_stability(
    tensor: torch.Tensor,
    name: str = "tensor",
    check_finite: bool = True,
    check_range: Optional[Tuple[float, float]] = None,
    warn_only: bool = True
) -> bool:
    """
    检查张量的数值稳定性
    
    Args:
        tensor: 要检查的张量
        name: 张量名称（用于日志）
        check_finite: 是否检查有限性
        check_range: 检查值域范围 (min, max)
        warn_only: 是否只警告而不抛出异常
        
    Returns:
        是否通过稳定性检查
    """
    logger = logging.getLogger(__name__)
    issues = []
    
    # 检查有限性
    if check_finite:
        if torch.isnan(tensor).any():
            issues.append("包含NaN值")
        
        if torch.isinf(tensor).any():
            issues.append("包含无穷值")
    
    # 检查值域范围
    if check_range is not None:
        min_val, max_val = check_range
        tensor_min = tensor.min().item()
        tensor_max = tensor.max().item()
        
        if tensor_min < min_val:
            issues.append(f"最小值{tensor_min}小于下界{min_val}")
        
        if tensor_max > max_val:
            issues.append(f"最大值{tensor_max}大于上界{max_val}")
    
    # 处理问题
    if issues:
        message = f"{name}数值稳定性检查失败: {'; '.join(issues)}"
        
        if warn_only:
            logger.warning(message)
            return False
        else:
            raise ValueError(message)
    
    return True


def compute_explained_variance(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """
    计算解释方差(Explained Variance)
    
    EV = 1 - Var(y_true - y_pred) / Var(y_true)
    
    Args:
        y_true: 真实值
        y_pred: 预测值
        
    Returns:
        解释方差
    """
    if len(y_true) <= 1:
        return 0.0
    
    var_y = torch.var(y_true)
    if var_y < 1e-8:
        return 0.0
    
    var_residual = torch.var(y_true - y_pred)
    explained_var = 1 - var_residual / var_y
    
    return float(explained_var)


def compute_policy_entropy(log_probs: torch.Tensor, probs: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    计算策略熵
    
    Args:
        log_probs: 对数概率
        probs: 概率（可选，如果提供则使用更精确的计算）
        
    Returns:
        策略熵
    """
    if probs is not None:
        # 使用概率计算熵: H = -Σ p*log(p)
        entropy = -(probs * log_probs).sum(dim=-1)
    else:
        # 使用对数概率近似计算熵
        entropy = -log_probs
    
    return entropy


def discount_cumsum(x: torch.Tensor, discount: float) -> torch.Tensor:
    """
    计算折扣累积和
    
    Args:
        x: 输入序列
        discount: 折扣因子
        
    Returns:
        折扣累积和
    """
    # 使用卷积实现高效的折扣累积和计算
    T = len(x)
    discounts = torch.pow(discount, torch.arange(T, device=x.device, dtype=x.dtype))
    
    # 翻转并计算卷积
    x_reversed = torch.flip(x, [0])
    discounts_reversed = torch.flip(discounts, [0])
    
    # 计算卷积
    cumsum_reversed = torch.conv1d(
        x_reversed.unsqueeze(0).unsqueeze(0),
        discounts_reversed.unsqueeze(0).unsqueeze(0),
        padding=T-1
    ).squeeze()[:T]
    
    # 翻转回来
    return torch.flip(cumsum_reversed, [0])


def safe_mean(tensor: torch.Tensor, dim: Optional[int] = None) -> torch.Tensor:
    """
    安全的均值计算，处理空张量情况
    
    Args:
        tensor: 输入张量
        dim: 计算维度
        
    Returns:
        均值
    """
    if tensor.numel() == 0:
        return torch.tensor(0.0, device=tensor.device, dtype=tensor.dtype)
    
    return tensor.mean(dim=dim)


def safe_std(tensor: torch.Tensor, dim: Optional[int] = None, eps: float = 1e-8) -> torch.Tensor:
    """
    安全的标准差计算
    
    Args:
        tensor: 输入张量
        dim: 计算维度
        eps: 数值稳定性常数
        
    Returns:
        标准差
    """
    if tensor.numel() <= 1:
        return torch.tensor(eps, device=tensor.device, dtype=tensor.dtype)
    
    std = tensor.std(dim=dim)
    return torch.clamp(std, min=eps)


def polyak_update(
    target_params: List[torch.Tensor],
    source_params: List[torch.Tensor],
    tau: float
) -> None:
    """
    Polyak平均更新目标网络参数
    
    target = τ * source + (1 - τ) * target
    
    Args:
        target_params: 目标网络参数
        source_params: 源网络参数
        tau: 更新系数
    """
    with torch.no_grad():
        for target_param, source_param in zip(target_params, source_params):
            target_param.data.mul_(1 - tau)
            target_param.data.add_(source_param.data, alpha=tau)


def get_device_info() -> Dict[str, Any]:
    """
    获取设备信息
    
    Returns:
        设备信息字典
    """
    info = {
        'cuda_available': torch.cuda.is_available(),
        'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'current_device': torch.cuda.current_device() if torch.cuda.is_available() else None,
        'device_name': torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'
    }
    
    if torch.cuda.is_available():
        info['memory_allocated'] = torch.cuda.memory_allocated()
        info['memory_reserved'] = torch.cuda.memory_reserved()
        info['max_memory_allocated'] = torch.cuda.max_memory_allocated()
    
    return info


def set_seed(seed: int) -> None:
    """
    设置随机种子以确保可重现性
    
    Args:
        seed: 随机种子
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # 确保CUDA操作的确定性
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def log_tensor_stats(tensor: torch.Tensor, name: str, logger: Optional[logging.Logger] = None) -> None:
    """
    记录张量统计信息
    
    Args:
        tensor: 张量
        name: 张量名称
        logger: 日志记录器
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    if tensor.numel() == 0:
        logger.debug(f"{name}: 空张量")
        return
    
    stats = {
        'shape': tuple(tensor.shape),
        'dtype': str(tensor.dtype),
        'device': str(tensor.device),
        'mean': float(tensor.mean()),
        'std': float(tensor.std()) if tensor.numel() > 1 else 0.0,
        'min': float(tensor.min()),
        'max': float(tensor.max()),
        'has_nan': bool(torch.isnan(tensor).any()),
        'has_inf': bool(torch.isinf(tensor).any())
    }
    
    logger.debug(f"{name}统计: {stats}")


if __name__ == "__main__":
    # 测试训练工具函数
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # 设置随机种子
    set_seed(42)
    
    # 测试GAE计算
    logger.info("测试GAE计算...")
    T = 100
    rewards = torch.randn(T)
    values = torch.randn(T + 1)
    dones = torch.zeros(T, dtype=torch.bool)
    dones[49] = True  # 在中间设置一个终止点
    
    advantages, returns = compute_gae(rewards, values, dones, gamma=0.99, gae_lambda=0.95)
    
    logger.info(f"优势函数形状: {advantages.shape}")
    logger.info(f"回报形状: {returns.shape}")
    logger.info(f"优势函数统计: 均值={advantages.mean():.4f}, 标准差={advantages.std():.4f}")
    
    # 测试数值稳定性检查
    logger.info("\n测试数值稳定性检查...")
    
    # 正常张量
    normal_tensor = torch.randn(10)
    is_stable = check_numerical_stability(normal_tensor, "正常张量")
    logger.info(f"正常张量稳定性: {is_stable}")
    
    # 包含NaN的张量
    nan_tensor = torch.tensor([1.0, 2.0, float('nan'), 4.0])
    is_stable = check_numerical_stability(nan_tensor, "NaN张量", warn_only=True)
    logger.info(f"NaN张量稳定性: {is_stable}")
    
    # 测试梯度裁剪
    logger.info("\n测试梯度裁剪...")
    
    # 创建带梯度的参数
    param1 = torch.randn(10, requires_grad=True)
    param2 = torch.randn(5, requires_grad=True)
    
    # 模拟梯度
    loss = (param1.sum() + param2.sum()) ** 2
    loss.backward()
    
    # 裁剪前的梯度范数
    grad_norm_before = torch.norm(torch.cat([param1.grad.flatten(), param2.grad.flatten()]))
    logger.info(f"裁剪前梯度范数: {grad_norm_before:.4f}")
    
    # 执行梯度裁剪
    clipped_norm = clip_grad_norm([param1, param2], max_norm=1.0)
    
    # 裁剪后的梯度范数
    grad_norm_after = torch.norm(torch.cat([param1.grad.flatten(), param2.grad.flatten()]))
    logger.info(f"裁剪后梯度范数: {grad_norm_after:.4f}")
    logger.info(f"返回的原始范数: {clipped_norm:.4f}")
    
    # 测试解释方差
    logger.info("\n测试解释方差...")
    y_true = torch.randn(100)
    y_pred = y_true + 0.1 * torch.randn(100)  # 添加少量噪声
    
    explained_var = compute_explained_variance(y_true, y_pred)
    logger.info(f"解释方差: {explained_var:.4f}")
    
    # 测试设备信息
    logger.info("\n设备信息:")
    device_info = get_device_info()
    for key, value in device_info.items():
        logger.info(f"  {key}: {value}")
    
    logger.info("训练工具函数测试完成！")