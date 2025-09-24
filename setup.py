#!/usr/bin/env python3
"""
PPO算法学生行为优化项目安装配置
Author: sunsky

使用方法:
    开发模式安装: pip install -e .
    正常安装: pip install .
    构建分发包: python setup.py sdist bdist_wheel
"""

from setuptools import setup, find_packages
import os

# 读取README文件作为长描述
def read_readme():
    readme_path = os.path.join(os.path.dirname(__file__), 'README.md')
    if os.path.exists(readme_path):
        with open(readme_path, 'r', encoding='utf-8') as f:
            return f.read()
    return "PPO算法学生行为优化项目"

# 读取requirements.txt获取依赖
def read_requirements():
    requirements_path = os.path.join(os.path.dirname(__file__), 'requirements.txt')
    requirements = []
    if os.path.exists(requirements_path):
        with open(requirements_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                # 跳过注释和空行
                if line and not line.startswith('#'):
                    # 移除行内注释
                    if '#' in line:
                        line = line.split('#')[0].strip()
                    if line:
                        requirements.append(line)
    return requirements

setup(
    # 基本信息
    name="ppo-student-optimization",
    version="0.1.0",
    author="sunsky",
    author_email="sunsky@example.com",
    description="基于PPO算法的学生行为优化强化学习项目",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/sunsky/ppo-student-optimization",
    
    # 包配置
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    
    # Python版本要求
    python_requires=">=3.8",
    
    # 依赖管理
    install_requires=read_requirements(),
    
    # 额外依赖组
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "isort>=5.12.0",
            "mypy>=1.4.0",
        ],
        "gpu": [
            "torch>=2.0.0+cu118",
            "torchvision>=0.15.0+cu118",
        ],
        "distributed": [
            "torch-distributed>=0.1.0",
        ],
        "notebook": [
            "jupyter>=1.0.0",
            "ipykernel>=6.24.0",
            "ipywidgets>=8.0.0",
        ],
    },
    
    # 分类信息
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    
    # 关键词
    keywords="reinforcement-learning ppo student-optimization deep-learning pytorch",
    
    # 项目URLs
    project_urls={
        "Bug Reports": "https://github.com/sunsky/ppo-student-optimization/issues",
        "Source": "https://github.com/sunsky/ppo-student-optimization",
        "Documentation": "https://github.com/sunsky/ppo-student-optimization/docs",
    },
    
    # 命令行工具
    entry_points={
        "console_scripts": [
            "ppo-train=src.training.train:main",
            "ppo-eval=src.evaluation.evaluate:main",
            "ppo-data=src.data_fusion.preprocess:main",
        ],
    },
    
    # 包含数据文件
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.yml", "*.json", "*.txt"],
    },
    
    # 排除测试文件
    exclude_package_data={
        "": ["tests/*", "*.pyc", "__pycache__/*"],
    },
    
    # Zip安全
    zip_safe=False,
)