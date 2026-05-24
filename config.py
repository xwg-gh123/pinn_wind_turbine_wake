"""
配置文件 - 风机尾流场重构PINN项目
基于论文: 基于稀疏测点和物理信息神经网络PINN的风机尾流场重构
"""

class Config:
    """项目配置类"""
    
    # ==================== 风机参数 ====================
    # NTNU BT1 风洞实验参数
    D = 0.894  # 风轮直径 (m)
    R = D / 2   # 风轮半径 (m)
    hub_height = 0.817  # 轮毂高度 (m)
    
    # 流场参数
    U_ref = 10.0  # 入流速度 (m/s)
    TSR = 6  # 叶尖速比
    turbulence_intensity = 0.003  # 湍流强度 0.3%
    
    # ==================== 计算域参数 ====================
    # 测风线位置（相对于风轮直径D）
    downstream_positions = [1.0, 3.0, 5.0]  # 1D, 3D, 5D
    measurement_line_length = 1.0  # 测风线长度为1D
    num_points_per_line = 101  # 每条测风线的测点数
    
    # ==================== 时间参数 ====================
    total_time_steps = 3000  # 总时间步数
    training_time_steps = 2400  # 训练集时间步数
    test_time_steps = 600  # 测试集时间步数
    rotation_angle_per_step = 3.0  # 每个时间步的转动角度（度）
    total_rotations = 25  # 总转动圈数
    
    # ==================== 神经网络参数 ====================
    input_dim = 5  # 输入维度: (r, θ, x, y, z)
    output_dim = 3  # 输出维度: (u, v, w)
    hidden_layers = 12  # 隐藏层数量
    hidden_neurons = 128  # 每层神经元数量
    activation = 'tanh'  # 激活函数
    
    # ==================== 训练参数 ====================
    batch_size = 1024
    learning_rate = 1e-3
    num_epochs = 500
    physics_loss_weight = 1.0  # 物理损失权重 f
    
    # ==================== 数据处理 ====================
    normalization_method = 'minmax'  # 归一化方法
    
    # ==================== 路径配置 ====================
    data_dir = 'data'
    model_dir = 'models'
    result_dir = 'results'
    checkpoint_dir = 'checkpoints'
    
    # ==================== 设备配置 ====================
    device = 'cuda'  # 'cuda' or 'cpu'
    
    @classmethod
    def get_total_data_points(cls):
        """计算总数据点数"""
        return cls.training_time_steps * len(cls.downstream_positions) * cls.num_points_per_line
    
    @classmethod
    def print_config(cls):
        """打印配置信息"""
        print("=" * 60)
        print("PINN 风机尾流场重构 - 配置信息")
        print("=" * 60)
        print(f"风轮直径 D = {cls.D} m")
        print(f"入流速度 U_ref = {cls.U_ref} m/s")
        print(f"叶尖速比 TSR = {cls.TSR}")
        print(f"测风线位置: {cls.downstream_positions} D")
        print(f"每条测风线测点数: {cls.num_points_per_line}")
        print(f"总时间步数: {cls.total_time_steps}")
        print(f"训练集时间步数: {cls.training_time_steps}")
        print(f"网络架构: {cls.hidden_layers}层 x {cls.hidden_neurons}神经元")
        print(f"物理损失权重: {cls.physics_loss_weight}")
        print(f"总训练数据点: {cls.get_total_data_points()}")
        print("=" * 60)


if __name__ == "__main__":
    Config.print_config()
