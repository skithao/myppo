#!/usr/bin/env python3
"""
PPO项目依赖安装脚本
Author: sunsky

功能:
- 自动检测CUDA版本
- 安装对应的PyTorch版本
- 验证安装结果
- 提供环境诊断

使用方法:
    python scripts/setup/install_dependencies.py
    python scripts/setup/install_dependencies.py --gpu  # 强制GPU版本
    python scripts/setup/install_dependencies.py --cpu  # 强制CPU版本
"""

import argparse
import subprocess
import sys
import os
import platform
from pathlib import Path

def run_command(cmd, check=True):
    """运行命令并返回结果"""
    print(f"执行命令: {cmd}")
    try:
        result = subprocess.run(
            cmd, shell=True, check=check, 
            capture_output=True, text=True
        )
        if result.stdout:
            print(result.stdout)
        return result
    except subprocess.CalledProcessError as e:
        print(f"命令执行失败: {e}")
        if e.stderr:
            print(f"错误信息: {e.stderr}")
        if check:
            sys.exit(1)
        return e

def check_cuda_version():
    """检测CUDA版本"""
    try:
        result = run_command("nvidia-smi", check=False)
        if result.returncode == 0:
            # 从nvidia-smi输出中提取CUDA版本
            output = result.stdout
            for line in output.split('\n'):
                if 'CUDA Version:' in line:
                    cuda_version = line.split('CUDA Version:')[1].strip().split()[0]
                    print(f"检测到CUDA版本: {cuda_version}")
                    return cuda_version
        return None
    except Exception as e:
        print(f"CUDA检测失败: {e}")
        return None

def get_pytorch_install_command(force_cpu=False, force_gpu=False):
    """获取PyTorch安装命令"""
    if force_cpu:
        return "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu"
    
    cuda_version = check_cuda_version()
    
    if cuda_version and not force_cpu:
        # 根据CUDA版本选择对应的PyTorch
        if cuda_version.startswith('12.'):
            return "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
        elif cuda_version.startswith('11.8'):
            return "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118"
        elif cuda_version.startswith('11.7'):
            return "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117"
        else:
            print(f"不支持的CUDA版本: {cuda_version}，使用CPU版本")
            return "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu"
    else:
        print("未检测到CUDA或强制使用CPU版本")
        return "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu"

def install_pytorch(force_cpu=False, force_gpu=False):
    """安装PyTorch"""
    print("=" * 50)
    print("安装PyTorch...")
    print("=" * 50)
    
    pytorch_cmd = get_pytorch_install_command(force_cpu, force_gpu)
    run_command(pytorch_cmd)
    
    # 验证安装
    try:
        import torch
        print(f"PyTorch版本: {torch.__version__}")
        print(f"CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA设备数量: {torch.cuda.device_count()}")
            print(f"当前CUDA设备: {torch.cuda.get_device_name()}")
    except ImportError:
        print("PyTorch安装失败!")
        sys.exit(1)

def install_requirements():
    """安装其他依赖"""
    print("=" * 50)
    print("安装其他依赖...")
    print("=" * 50)
    
    # 获取项目根目录
    project_root = Path(__file__).parent.parent.parent
    requirements_file = project_root / "requirements.txt"
    
    if requirements_file.exists():
        run_command(f"pip install -r {requirements_file}")
    else:
        print("requirements.txt文件不存在，跳过依赖安装")

def verify_installation():
    """验证安装结果"""
    print("=" * 50)
    print("验证安装结果...")
    print("=" * 50)
    
    # 检查关键包
    packages_to_check = [
        "torch", "torchvision", "numpy", "pandas", 
        "gymnasium", "matplotlib", "tensorboard"
    ]
    
    for package in packages_to_check:
        try:
            __import__(package)
            print(f"✓ {package} 安装成功")
        except ImportError:
            print(f"✗ {package} 安装失败")

def check_environment():
    """环境诊断"""
    print("=" * 50)
    print("环境诊断...")
    print("=" * 50)
    
    print(f"操作系统: {platform.system()} {platform.release()}")
    print(f"Python版本: {sys.version}")
    print(f"Python路径: {sys.executable}")
    
    # 检查GPU
    cuda_version = check_cuda_version()
    if cuda_version:
        print(f"CUDA版本: {cuda_version}")
    else:
        print("未检测到CUDA")
    
    # 检查内存
    try:
        import psutil
        memory = psutil.virtual_memory()
        print(f"系统内存: {memory.total // (1024**3)} GB")
        print(f"可用内存: {memory.available // (1024**3)} GB")
    except ImportError:
        print("无法获取内存信息 (需要安装psutil)")

def main():
    parser = argparse.ArgumentParser(description="PPO项目依赖安装脚本")
    parser.add_argument("--cpu", action="store_true", help="强制安装CPU版本")
    parser.add_argument("--gpu", action="store_true", help="强制安装GPU版本")
    parser.add_argument("--check-only", action="store_true", help="仅检查环境，不安装")
    parser.add_argument("--verify-only", action="store_true", help="仅验证安装")
    
    args = parser.parse_args()
    
    if args.check_only:
        check_environment()
        return
    
    if args.verify_only:
        verify_installation()
        return
    
    print("PPO项目依赖安装开始...")
    
    # 环境检查
    check_environment()
    
    # 升级pip
    print("升级pip...")
    run_command(f"{sys.executable} -m pip install --upgrade pip")
    
    # 安装PyTorch
    install_pytorch(force_cpu=args.cpu, force_gpu=args.gpu)
    
    # 安装其他依赖
    install_requirements()
    
    # 验证安装
    verify_installation()
    
    print("=" * 50)
    print("依赖安装完成!")
    print("=" * 50)
    print("下一步:")
    print("1. 运行 'python scripts/setup/check_environment.py' 进行环境检查")
    print("2. 运行 'make preprocess' 进行数据预处理")
    print("3. 运行 'make run-train' 开始训练")

if __name__ == "__main__":
    main()