"""
模型训练脚本
"""

import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from config import Config
from models.network import MLP, PINN, count_parameters
from data.dataset import load_and_split_data, create_dataloaders
from data.generate_data import WakeFieldGenerator, save_data_to_npz


class Trainer:
    """训练器类"""
    
    def __init__(self, model, config=Config, use_physics=True):
        """
        初始化训练器
        
        参数:
            model: 神经网络模型
            config: 配置对象
            use_physics: 是否使用物理约束
        """
        self.config = config
        self.model = model
        self.use_physics = use_physics
        
        # 设备
        self.device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # 优化器
        self.optimizer = torch.optim.Adamax(model.parameters(), lr=config.learning_rate)
        
        # 损失函数
        self.criterion = nn.MSELoss()
        
        # 记录训练过程
        self.train_losses = []
        self.test_losses = []
        self.data_losses = []
        self.physics_losses = []
        self.train_r2_scores = []
        self.test_r2_scores = []
        
        # 创建保存目录
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        os.makedirs(config.result_dir, exist_ok=True)
    
    def compute_r2_score(self, y_true, y_pred):
        """
        计算决定系数 R²
        
        R² = 1 - Σ(y_true - y_pred)² / Σ(y_true - y_mean)²
        """
        y_true = y_true.detach().cpu().numpy()
        y_pred = y_pred.detach().cpu().numpy()
        
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2)
        
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        return r2
    
    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        epoch_loss = 0.0
        epoch_data_loss = 0.0
        epoch_physics_loss = 0.0
        all_r2 = []
        
        for inputs, outputs in train_loader:
            inputs = inputs.to(self.device)
            outputs = outputs.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.use_physics:
                # PINN: 计算总损失
                total_loss, data_loss, physics_loss = self.model.compute_total_loss(
                    inputs, outputs, self.criterion
                )
                epoch_data_loss += data_loss.item()
                epoch_physics_loss += physics_loss.item()
            else:
                # MLP: 只计算数据损失
                predictions = self.model(inputs)
                total_loss = self.criterion(predictions, outputs)
                data_loss = total_loss
                physics_loss = torch.tensor(0.0)
                epoch_data_loss += data_loss.item()
                epoch_physics_loss += 0.0
            
            total_loss.backward()
            self.optimizer.step()
            
            epoch_loss += total_loss.item()
            
            # 计算R²
            with torch.no_grad():
                if self.use_physics:
                    pred = self.model(inputs)
                else:
                    pred = predictions
                r2 = self.compute_r2_score(outputs, pred)
                all_r2.append(r2)
        
        num_batches = len(train_loader)
        return {
            'loss': epoch_loss / num_batches,
            'data_loss': epoch_data_loss / num_batches,
            'physics_loss': epoch_physics_loss / num_batches,
            'r2': np.mean(all_r2)
        }
    
    def evaluate(self, test_loader):
        """评估模型"""
        self.model.eval()
        epoch_loss = 0.0
        all_r2 = []
        
        with torch.no_grad():
            for inputs, outputs in test_loader:
                inputs = inputs.to(self.device)
                outputs = outputs.to(self.device)
                
                predictions = self.model(inputs)
                loss = self.criterion(predictions, outputs)
                
                epoch_loss += loss.item()
                
                # 计算R²
                r2 = self.compute_r2_score(outputs, predictions)
                all_r2.append(r2)
        
        num_batches = len(test_loader)
        return {
            'loss': epoch_loss / num_batches,
            'r2': np.mean(all_r2)
        }
    
    def train(self, train_loader, test_loader, num_epochs=None):
        """
        训练模型
        
        参数:
            train_loader: 训练数据加载器
            test_loader: 测试数据加载器
            num_epochs: 训练轮数
        """
        if num_epochs is None:
            num_epochs = self.config.num_epochs
        
        print("=" * 60)
        print(f"开始训练 {'PINN' if self.use_physics else 'MLP'} 模型")
        print("=" * 60)
        print(f"设备: {self.device}")
        print(f"训练轮数: {num_epochs}")
        print(f"模型参数数量: {count_parameters(self.model):,}")
        print("=" * 60)
        
        best_test_r2 = 0.0
        best_epoch = 0
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            # 训练
            train_metrics = self.train_epoch(train_loader)
            
            # 评估
            test_metrics = self.evaluate(test_loader)
            
            # 记录
            self.train_losses.append(train_metrics['loss'])
            self.test_losses.append(test_metrics['loss'])
            self.data_losses.append(train_metrics['data_loss'])
            self.physics_losses.append(train_metrics['physics_loss'])
            self.train_r2_scores.append(train_metrics['r2'])
            self.test_r2_scores.append(test_metrics['r2'])
            
            # 打印进度
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}]")
                print(f"  Train - Loss: {train_metrics['loss']:.6f}, "
                      f"R2: {train_metrics['r2']:.4f}")
                if self.use_physics:
                    print(f"    Data Loss: {train_metrics['data_loss']:.6f}, "
                          f"Physics Loss: {train_metrics['physics_loss']:.6f}")
                print(f"  Test - Loss: {test_metrics['loss']:.6f}, "
                      f"R2: {test_metrics['r2']:.4f}")
            
            # 保存最佳模型
            if test_metrics['r2'] > best_test_r2:
                best_test_r2 = test_metrics['r2']
                best_epoch = epoch + 1
                self.save_checkpoint(epoch, is_best=True)
        
        total_time = time.time() - start_time
        
        print("\n" + "=" * 60)
        print("Training completed!")
        print("=" * 60)
        print(f"Total training time: {total_time:.2f} seconds")
        print(f"Best test R2: {best_test_r2:.4f} (Epoch {best_epoch})")
        print("=" * 60)
        
        # 保存训练历史
        self.save_training_history()
        
        return best_test_r2
    
    def save_checkpoint(self, epoch, is_best=False):
        """保存模型检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'test_losses': self.test_losses,
            'train_r2_scores': self.train_r2_scores,
            'test_r2_scores': self.test_r2_scores
        }
        
        if is_best:
            path = f"{self.config.checkpoint_dir}/best_model.pth"
            torch.save(checkpoint, path)
    
    def save_training_history(self):
        """保存训练历史"""
        history = {
            'train_losses': self.train_losses,
            'test_losses': self.test_losses,
            'data_losses': self.data_losses,
            'physics_losses': self.physics_losses,
            'train_r2_scores': self.train_r2_scores,
            'test_r2_scores': self.test_r2_scores
        }
        
        path = f"{self.config.result_dir}/training_history.npz"
        np.savez(path, **history)
        print(f"训练历史已保存到 {path}")
    
    def plot_training_curves(self):
        """绘制训练曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 损失曲线
        axes[0, 0].plot(self.train_losses, label='训练损失', linewidth=2)
        axes[0, 0].plot(self.test_losses, label='测试损失', linewidth=2)
        axes[0, 0].set_xlabel('Epoch', fontsize=12)
        axes[0, 0].set_ylabel('Loss', fontsize=12)
        axes[0, 0].set_title('损失曲线', fontsize=14)
        axes[0, 0].legend(fontsize=10)
        axes[0, 0].grid(True, alpha=0.3)
        
        # R²曲线
        axes[0, 1].plot(self.train_r2_scores, label='训练 R²', linewidth=2)
        axes[0, 1].plot(self.test_r2_scores, label='测试 R²', linewidth=2)
        axes[0, 1].set_xlabel('Epoch', fontsize=12)
        axes[0, 1].set_ylabel('R²', fontsize=12)
        axes[0, 1].set_title('决定系数曲线', fontsize=14)
        axes[0, 1].legend(fontsize=10)
        axes[0, 1].grid(True, alpha=0.3)
        
        if self.use_physics:
            # 数据损失和物理损失
            axes[1, 0].plot(self.data_losses, label='数据损失', linewidth=2)
            axes[1, 0].plot(self.physics_losses, label='物理损失', linewidth=2)
            axes[1, 0].set_xlabel('Epoch', fontsize=12)
            axes[1, 0].set_ylabel('Loss', fontsize=12)
            axes[1, 0].set_title('损失分解', fontsize=14)
            axes[1, 0].legend(fontsize=10)
            axes[1, 0].grid(True, alpha=0.3)
        
        # 训练vs测试R²对比
        axes[1, 1].scatter(self.train_r2_scores, self.test_r2_scores, alpha=0.5, s=10)
        axes[1, 1].plot([0, 1], [0, 1], 'r--', label='理想情况')
        axes[1, 1].set_xlabel('训练 R²', fontsize=12)
        axes[1, 1].set_ylabel('测试 R²', fontsize=12)
        axes[1, 1].set_title('训练 vs 测试 R²', fontsize=14)
        axes[1, 1].legend(fontsize=10)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        model_name = 'PINN' if self.use_physics else 'MLP'
        save_path = f"{self.config.result_dir}/{model_name}_training_curves.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"训练曲线已保存到 {save_path}")
        
        plt.close()


def main():
    """主函数"""
    config = Config
    config.print_config()
    
    # 生成或加载数据
    data_path = f"{config.data_dir}/wake_data.npz"
    
    if not os.path.exists(data_path):
        print("\n生成训练数据...")
        generator = WakeFieldGenerator(config)
        data = generator.generate_measurement_data()
        save_data_to_npz(data, data_path)
    
    # 加载数据
    print("\n加载数据...")
    train_dataset, test_dataset = load_and_split_data(data_path, config)
    train_loader, test_loader = create_dataloaders(train_dataset, test_dataset, config)
    
    # 训练MLP（无物理约束）
    print("\n" + "=" * 60)
    print("训练 MLP 模型（无物理约束）")
    print("=" * 60)
    
    mlp = MLP(config)
    mlp_trainer = Trainer(mlp, config, use_physics=False)
    mlp_r2 = mlp_trainer.train(train_loader, test_loader, num_epochs=200)
    mlp_trainer.plot_training_curves()
    
    # 训练PINN（有物理约束）
    print("\n" + "=" * 60)
    print("训练 PINN 模型（有物理约束）")
    print("=" * 60)
    
    pinn = PINN(config)
    pinn_trainer = Trainer(pinn, config, use_physics=True)
    pinn_r2 = pinn_trainer.train(train_loader, test_loader, num_epochs=200)
    pinn_trainer.plot_training_curves()
    
    # 对比结果
    print("\n" + "=" * 60)
    print("Model Performance Comparison")
    print("=" * 60)
    print(f"MLP Test R2: {mlp_r2:.4f}")
    print(f"PINN Test R2: {pinn_r2:.4f}")
    print(f"PINN Improvement: {(pinn_r2 - mlp_r2) / mlp_r2 * 100:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
