# PPO项目Makefile
# Author: sunsky
# 提供常用开发命令的快捷方式

.PHONY: help install install-dev test lint format clean build docs run-train run-eval

# 默认目标
help:
	@echo "PPO算法学生行为优化项目 - 可用命令:"
	@echo ""
	@echo "环境管理:"
	@echo "  install      - 安装项目依赖"
	@echo "  install-dev  - 安装开发依赖"
	@echo "  clean        - 清理临时文件和缓存"
	@echo ""
	@echo "代码质量:"
	@echo "  test         - 运行所有测试"
	@echo "  test-unit    - 运行单元测试"
	@echo "  test-integration - 运行集成测试"
	@echo "  lint         - 代码检查"
	@echo "  format       - 代码格式化"
	@echo "  type-check   - 类型检查"
	@echo ""
	@echo "构建和部署:"
	@echo "  build        - 构建分发包"
	@echo "  docs         - 生成文档"
	@echo ""
	@echo "训练和评估:"
	@echo "  run-train    - 运行训练"
	@echo "  run-eval     - 运行评估"
	@echo "  tensorboard  - 启动TensorBoard"
	@echo ""
	@echo "数据处理:"
	@echo "  preprocess   - 数据预处理"
	@echo "  download-data - 下载数据集"

# 环境管理
install:
	pip install -e .

install-dev:
	pip install -e ".[dev,notebook]"
	pre-commit install

# 代码质量
test:
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v

test-gpu:
	pytest tests/ -v -m gpu

lint:
	flake8 src/ tests/
	mypy src/

format:
	black src/ tests/
	isort src/ tests/

type-check:
	mypy src/

# 构建
build:
	python -m build

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

# 文档
docs:
	cd docs && make html

# 训练和评估
run-train:
	python -m src.training.train --config configs/training/default.yaml

run-eval:
	python -m src.evaluation.evaluate --config configs/evaluation/default.yaml

tensorboard:
	tensorboard --logdir logs/tensorboard --port 6006

# 数据处理
preprocess:
	python -m src.data_fusion.preprocess --config configs/data/default.yaml

download-data:
	python scripts/data/download_datasets.py

# 实验管理
experiment:
	python scripts/training/run_experiment.py --config configs/experiments/$(EXP_NAME).yaml

# 性能分析
profile:
	python -m cProfile -o profile.stats -m src.training.train --config configs/training/profile.yaml
	python -c "import pstats; pstats.Stats('profile.stats').sort_stats('cumulative').print_stats(20)"

# 安全检查
security:
	bandit -r src/
	safety check

# 依赖更新
update-deps:
	pip-compile requirements.in
	pip-compile requirements-dev.in

# Docker相关（如果需要）
docker-build:
	docker build -t ppo-student-optimization .

docker-run:
	docker run -it --gpus all -v $(PWD):/workspace ppo-student-optimization

# 分布式训练
train-distributed:
	torchrun --nproc_per_node=2 src/training/train.py --config configs/training/distributed.yaml

# 模型导出
export-model:
	python scripts/deployment/export_model.py --model-path checkpoints/best_model.pth --format onnx

# 基准测试
benchmark:
	python scripts/evaluation/benchmark.py --config configs/evaluation/benchmark.yaml

# 数据验证
validate-data:
	python scripts/data/validate_datasets.py

# 环境检查
check-env:
	python scripts/setup/check_environment.py

# 快速开始
quickstart: install-dev preprocess run-train

# CI/CD相关
ci: lint test

# 发布相关
release: clean build
	twine upload dist/*

# 开发服务器（如果有web界面）
serve:
	python scripts/utils/dev_server.py --port 8080