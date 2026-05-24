"""
主运行脚本 - 风机尾流场重构PINN项目
"""

import os
import sys
import torch
import numpy as np

from config import Config
from data.generate_data import WakeFieldGenerator, save_data_to_npz
from data.dataset import load_and_split_data, create_dataloaders
from models.network import MLP, PINN
from train import Trainer
from utils.visualization import WakeFieldVisualizer, evaluate_full_field_reconstruction


def run_experiment(config=Config):
    """
    运行完整实验
    
    参数:
        config: 配置对象
    """
    print("\n" + "=" * 80)
    print("风机尾流场重构 - PINN实验")
    print("基于论文: 基于稀疏测点和物理信息神经网络PINN的风机尾流场重构")
    print("=" * 80)
    
    config.print_config()
    
    # 步骤1: 生成数据
    print("\n" + "=" * 80)
    print("步骤1: 生成训练数据")
    print("=" * 80)
    
    data_path = f"{config.data_dir}/wake_data.npz"
    
    if not os.path.exists(data_path):
        print("生成新的训练数据...")
        generator = WakeFieldGenerator(config)
        data = generator.generate_measurement_data()
        save_data_to_npz(data, data_path)
    else:
        print(f"数据已存在: {data_path}")
    
    # 步骤2: 加载数据
    print("\n" + "=" * 80)
    print("步骤2: 加载和预处理数据")
    print("=" * 80)
    
    train_dataset, test_dataset = load_and_split_data(data_path, config)
    train_loader, test_loader = create_dataloaders(train_dataset, test_dataset, config)
    
    # 步骤3: 训练MLP（无物理约束）
    print("\n" + "=" * 80)
    print("步骤3: 训练MLP模型（无物理约束）")
    print("=" * 80)
    
    mlp = MLP(config)
    mlp_trainer = Trainer(mlp, config, use_physics=False)
    mlp_test_r2 = mlp_trainer.train(train_loader, test_loader, num_epochs=200)
    mlp_trainer.plot_training_curves()
    
    # 步骤4: 训练PINN（有物理约束）
    print("\n" + "=" * 80)
    print("步骤4: 训练PINN模型（有物理约束）")
    print("=" * 80)
    
    pinn = PINN(config)
    pinn_trainer = Trainer(pinn, config, use_physics=True)
    pinn_test_r2 = pinn_trainer.train(train_loader, test_loader, num_epochs=200)
    pinn_trainer.plot_training_curves()
    
    # 步骤5: 全场重构评估
    print("\n" + "=" * 80)
    print("步骤5: 全场重构性能评估")
    print("=" * 80)
    
    # 加载最佳模型
    mlp_checkpoint = torch.load(f"{config.checkpoint_dir}/best_model.pth")
    mlp.load_state_dict(mlp_checkpoint['model_state_dict'])
    
    pinn_checkpoint = torch.load(f"{config.checkpoint_dir}/best_model.pth")
    pinn.load_state_dict(pinn_checkpoint['model_state_dict'])
    
    # 评估MLP
    print("\n评估MLP全场重构:")
    mlp_metrics = evaluate_full_field_reconstruction(mlp, config, time_step=2500)
    
    # 评估PINN
    print("\n评估PINN全场重构:")
    pinn_metrics = evaluate_full_field_reconstruction(pinn, config, time_step=2500)
    
    # 步骤6: 可视化对比
    print("\n" + "=" * 80)
    print("步骤6: 生成可视化对比图")
    print("=" * 80)
    
    visualizer = WakeFieldVisualizer(config)
    
    # 对比尾流场
    visualizer.compare_wake_fields(
        mlp_metrics['X'], mlp_metrics['Z'],
        mlp_metrics['U_true'], mlp_metrics['U_pred'], pinn_metrics['U_pred'],
        title="尾流场重构对比 (r=30, θ=0°)",
        save_path=f"{config.result_dir}/wake_field_comparison.png"
    )
    
    # 误差分布
    error_mlp = mlp_metrics['U_pred'] - mlp_metrics['U_true']
    error_pinn = pinn_metrics['U_pred'] - pinn_metrics['U_true']
    
    visualizer.plot_error_distribution(
        mlp_metrics['X'], mlp_metrics['Z'],
        error_mlp, error_pinn,
        title="尾流场重构误差分布",
        save_path=f"{config.result_dir}/error_distribution.png"
    )
    
    # 步骤7: 总结结果
    print("\n" + "=" * 80)
    print("实验结果总结")
    print("=" * 80)
    
    print("\n测试集性能:")
    print(f"  MLP 测试 R²: {mlp_test_r2:.4f}")
    print(f"  PINN 测试 R²: {pinn_test_r2:.4f}")
    
    print("\n全场重构性能:")
    print(f"  MLP 全场 R²: {mlp_metrics['r2']:.4f}")
    print(f"  PINN 全场 R²: {pinn_metrics['r2']:.4f}")
    
    print("\n性能提升:")
    test_improvement = (pinn_test_r2 - mlp_test_r2) / mlp_test_r2 * 100
    field_improvement = (pinn_metrics['r2'] - mlp_metrics['r2']) / abs(mlp_metrics['r2']) * 100
    
    print(f"  测试集 R² 提升: {test_improvement:.2f}%")
    print(f"  全场 R² 提升: {field_improvement:.2f}%")
    
    print("\n" + "=" * 80)
    print("实验完成！")
    print("=" * 80)
    
    # 保存结果摘要
    summary = {
        'mlp_test_r2': mlp_test_r2,
        'pinn_test_r2': pinn_test_r2,
        'mlp_field_r2': mlp_metrics['r2'],
        'pinn_field_r2': pinn_metrics['r2'],
        'test_improvement': test_improvement,
        'field_improvement': field_improvement
    }
    
    np.savez(f"{config.result_dir}/experiment_summary.npz", **summary)
    print(f"\n结果摘要已保存到 {config.result_dir}/experiment_summary.npz")
    
    return summary


if __name__ == "__main__":
    # 运行实验
    summary = run_experiment(Config)
