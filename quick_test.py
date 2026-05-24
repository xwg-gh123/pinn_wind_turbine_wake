"""
快速测试脚本 - 验证整个流程
"""

import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import numpy as np

from config import Config
from data.dataset import load_and_split_data, create_dataloaders
from models.network import MLP, PINN
from train import Trainer

def quick_test():
    """快速测试整个流程"""
    print("\n" + "=" * 80)
    print("快速测试 - PINN风机尾流场重构")
    print("=" * 80)
    
    config = Config
    config.num_epochs = 50  # 减少训练轮数用于快速测试
    
    # 加载数据
    print("\n加载数据...")
    data_path = f"{config.data_dir}/wake_data.npz"
    train_dataset, test_dataset = load_and_split_data(data_path, config)
    train_loader, test_loader = create_dataloaders(train_dataset, test_dataset, config)
    
    # 训练MLP
    print("\n" + "=" * 80)
    print("训练MLP模型（快速测试，50轮）")
    print("=" * 80)
    
    mlp = MLP(config)
    mlp_trainer = Trainer(mlp, config, use_physics=False)
    mlp_r2 = mlp_trainer.train(train_loader, test_loader, num_epochs=50)
    mlp_trainer.plot_training_curves()
    
    # 训练PINN
    print("\n" + "=" * 80)
    print("训练PINN模型（快速测试，50轮）")
    print("=" * 80)
    
    pinn = PINN(config)
    pinn_trainer = Trainer(pinn, config, use_physics=True)
    pinn_r2 = pinn_trainer.train(train_loader, test_loader, num_epochs=50)
    pinn_trainer.plot_training_curves()
    
    # 结果对比
    print("\n" + "=" * 80)
    print("快速测试结果")
    print("=" * 80)
    print(f"MLP 测试 R²: {mlp_r2:.4f}")
    print(f"PINN 测试 R²: {pinn_r2:.4f}")
    print(f"PINN 相对提升: {(pinn_r2 - mlp_r2) / mlp_r2 * 100:.2f}%")
    print("=" * 80)
    
    return mlp_r2, pinn_r2


if __name__ == "__main__":
    mlp_r2, pinn_r2 = quick_test()
