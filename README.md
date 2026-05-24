# 风机尾流场重构 - PINN项目

基于论文《基于稀疏测点和物理信息神经网络PINN的风机尾流场重构》的复现代码

## 项目简介

本项目使用物理信息神经网络（Physics-Informed Neural Networks, PINN）从稀疏测点数据重构风机尾流场。核心创新在于将流体连续性方程作为物理约束嵌入神经网络训练过程，显著提升了模型在数据稀缺情况下的泛化性能。

## 核心方法

### 问题定义

- **输入**: 风机转动参数（圈数r、角度θ）+ 稀疏测点时空坐标（x, y, z）
- **输出**: 三维速度场（u, v, w）
- **测点分布**: 仅在1D、3D、5D下游布置3条测风线（计算域占比<0.1%）

### 网络架构

```
输入层 (5维) 
  → 12个隐藏层 (每层128神经元，带残差连接)
  → 输出层 (3维)
```

- 激活函数: tanh
- 优化器: Adamax
- 归一化: Min-Max归一化到[0,1]

### 物理约束

连续性方程（不可压缩流体质量守恒）:

```
∂u/∂x + ∂v/∂y + ∂w/∂z = 0
```

总损失函数:

```
Loss_total = Loss_data + f × Loss_physics
```

其中 `f` 为物理损失权重（默认为1.0）

## 项目结构

```
pinn_wind_turbine_wake/
├── config.py              # 配置文件
├── main.py                # 主运行脚本
├── train.py               # 训练脚本
├── data/
│   ├── generate_data.py   # 数据生成模块
│   └── dataset.py         # 数据加载模块
├── models/
│   └── network.py         # 神经网络定义
├── utils/
│   └── visualization.py   # 可视化模块
├── results/               # 结果保存目录
└── checkpoints/           # 模型检查点目录
```

## 安装依赖

```bash
pip install torch numpy matplotlib scikit-learn tqdm
```

## 使用方法

### 1. 快速开始

```bash
cd pinn_wind_turbine_wake
python main.py
```

这将自动完成：
- 生成训练数据
- 训练MLP模型（无物理约束）
- 训练PINN模型（有物理约束）
- 评估全场重构性能
- 生成可视化对比图

### 2. 分步运行

```python
# 生成数据
python data/generate_data.py

# 训练模型
python train.py

# 可视化
python utils/visualization.py
```

### 3. 自定义配置

修改 `config.py` 中的参数：

```python
class Config:
    # 网络架构
    hidden_layers = 12
    hidden_neurons = 128
    
    # 训练参数
    learning_rate = 1e-3
    num_epochs = 500
    batch_size = 1024
    
    # 物理损失权重
    physics_loss_weight = 1.0
```

## 实验结果

### 论文报告结果

| 模型 | 测试集 R² | 全场重构 R² |
|------|-----------|-------------|
| MLP (无物理约束) | 0.978 | 0.354 |
| PINN (有物理约束) | 0.986 | 0.835 |

**关键发现**:
- 物理约束对测试集精度提升有限（+0.8%）
- 物理约束显著提升全场重构性能（+136%）
- PINN成功捕捉尾流场不对称性等复杂特征

### 可视化结果

训练完成后，在 `results/` 目录下生成：

1. `MLP_training_curves.png` - MLP训练曲线
2. `PINN_training_curves.png` - PINN训练曲线
3. `wake_field_comparison.png` - 尾流场对比图
4. `error_distribution.png` - 误差分布图

## 技术细节

### 数据生成

使用Jensen尾流模型生成模拟数据：
- 速度亏损: 高斯型径向分布
- 旋转效应: 螺旋尾流特征
- 不对称性: 模拟实际尾流特性
- 湍流扰动: 添加随机噪声

### 自动微分

物理损失通过PyTorch自动微分计算：

```python
# 计算偏导数
u_x = torch.autograd.grad(u, x, create_graph=True)[0]
v_y = torch.autograd.grad(v, y, create_graph=True)[0]
w_z = torch.autograd.grad(w, z, create_graph=True)[0]

# 连续性方程残差
continuity_residual = u_x + v_y + w_z
physics_loss = torch.mean(continuity_residual ** 2)
```

### 残差连接

提升深层网络训练效率：

```python
class ResidualBlock(nn.Module):
    def forward(self, x):
        residual = x
        out = self.activation(self.fc1(x))
        out = self.fc2(out)
        out = out + residual  # 残差连接
        return self.activation(out)
```

## 参考文献

1. 叶茂坤, 王金光, 赵伟文, 万德成. 基于稀疏测点和物理信息神经网络PINN的风机尾流场重构[J]. 水动力学研究与进展, 2025, 40(3): 501-507.

2. Raissi M, Perdikaris P, Karniadakis G E. Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations[J]. Journal of Computational Physics, 2019, 378: 686-707.

## 许可证

本项目仅供学术研究使用。

## 联系方式

如有问题，请提交Issue或联系项目维护者。
