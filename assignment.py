"""
作业：用全连接神经网络拟合函数 y = x^2
要求：
1. 定义合适的全连接网络模型（可参考 SimpleFNN，但层数、神经元数可调整）
2. 编写训练循环，使用训练集 train_loader 进行训练，选择合适的损失函数和优化器
3. 训练完成后，运行测试评估部分，观察模型在测试集上的表现及拟合效果图
"""

# ==================== 1. 导入必要的库 ====================
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# 设置随机种子，保证结果可复现
np.random.seed(42)
torch.manual_seed(42)

# ==================== 2. 生成数据并保存为 CSV ====================
# 训练数据：在 [-3, 3] 区间内随机采样 200 个点，并添加少量噪声
x_train = np.random.uniform(-3, 3, size=(200, 1))
y_train = x_train**2 + 0.1 * np.random.randn(200, 1)

# 测试数据：在 [-3, 3] 区间内均匀取 100 个点（无噪声，用于评估真实拟合效果）
x_test = np.linspace(-3, 3, 100).reshape(-1, 1)
y_test = x_test**2

# 保存为 CSV 文件
train_data = np.hstack((x_train, y_train))
pd.DataFrame(train_data, columns=['x', 'y']).to_csv('assignment_train.csv', index=False)
test_data = np.hstack((x_test, y_test))
pd.DataFrame(test_data, columns=['x', 'y']).to_csv('assignment_test.csv', index=False)

print("数据已生成并保存为 assignment_train.csv 和 assignment_test.csv")

# ==================== 3. 定义 Dataset 类 ====================
class MyDataset(Dataset):
    """自定义数据集，从 CSV 读取数据并返回特征和标签的张量"""
    def __init__(self, file):
        df = pd.read_csv(file)
        x = df['x'].values.astype(np.float32)
        y = df['y'].values.astype(np.float32)
        self.x = torch.from_numpy(x).view(-1, 1)
        self.y = torch.from_numpy(y).view(-1, 1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

# 创建训练集和测试集的数据集对象
train_dataset = MyDataset('assignment_train.csv')
test_dataset = MyDataset('assignment_test.csv')

# ==================== 4. 创建 DataLoader ====================
batch_size = 16
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"训练集样本数: {len(train_dataset)}, 测试集样本数: {len(test_dataset)}")

# ==================== 5. 【待填写】模型定义 ====================
# TODO: 定义你的全连接网络模型，继承 nn.Module
# 提示：输入维度为1，输出维度为1，中间可包含若干隐藏层，使用 ReLU 等激活函数
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x

# 实例化你的模型，命名为 model
model = MyModel()

# ==================== 6. 【待填写】训练循环 ====================
# TODO: 设置损失函数、优化器，进行多轮训练，并打印训练过程中的损失
# 提示：使用 nn.MSELoss() 作为损失函数，优化器可用 Adam 或 SGD
# 建议训练不少于 100 个 epoch，每若干轮打印一次损失

# 请在此处编写训练代码
# 主训练循环

# ==================== 7. 测试评估 ====================
# 注意：测试部分假设你的模型变量名为 model，且已经训练完毕

# 将模型切换到评估模式
model.eval()

# 计算测试集上的均方误差
test_loss = 0.0
criterion = nn.MSELoss()
with torch.no_grad():
    for inputs, targets in test_loader:
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        test_loss += loss.item() * inputs.size(0)

test_mse = test_loss / len(test_dataset)
print(f"\n测试集均方误差 (MSE): {test_mse:.6f}")

# ==================== 8. 可视化拟合效果 ====================
# 生成密集点用于绘制光滑曲线
x_dense = np.linspace(-3, 3, 500).reshape(-1, 1).astype(np.float32)
x_tensor = torch.from_numpy(x_dense)

model.eval()
with torch.no_grad():
    y_pred = model(x_tensor).numpy()

y_true = x_dense**2  # 真实函数

plt.figure(figsize=(8, 5))
plt.scatter(x_train, y_train, s=10, alpha=0.6, label='Training data (with noise)')
plt.plot(x_dense, y_true, 'g-', linewidth=2, label='True function y = x^2')
plt.plot(x_dense, y_pred, 'r--', linewidth=2, label='Model prediction')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Fully connected network fitting y = x^2')
plt.legend()
plt.grid(True)
plt.show()