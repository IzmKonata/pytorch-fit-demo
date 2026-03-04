# 必要的库导入
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# 设置随机数种子
np.random.seed(42)
torch.manual_seed(42)

# 自定义dataset
class MyDataset(Dataset):
    def __init__(self, file):
        super().__init__()

        df = pd.read_csv(file) # 用Pd读取数据文件为dataframe格式

        x = df['x'].values.astype(np.float32) # 转为numpy张量
        y = df['y'].values.astype(np.float32)

        self.x = torch.from_numpy(x).view(-1,1) # 转为torch张量
        self.y = torch.from_numpy(y).view(-1,1)

    def __len__(self):
        return len(self.x)
        
    def __getitem__(self, index):
        return self.x[index], self.y[index]
    
train_dataset = MyDataset('train.csv')
test_dataset = MyDataset('test.csv')

# 初始化dataloader
batch_size = 16
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 定义模型
class SimpleFNN(nn.Module):
    def __init__(self):
        super().__init__()

        # 线性层
        self.fc1 = nn.Linear(1,10)
        self.fc2 = nn.Linear(10,10)
        self.fc3 = nn.Linear(10,1)

        # 激活函数
        self.relu = nn.ReLU()

    def forward(self, x):
        # 前向传播
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
model = SimpleFNN()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 打印模型结构
print('模型结构')
print(model)

# 主训练循环
n_epochs = 100

model.train()
for epoch in range(n_epochs):
    running_loss = 0.0
    for inputs, targets in train_dataloader:
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        optimizer.zero_grad() # 梯度清零
        loss.backward() # 反向传播
        optimizer.step() # 参数更新

        running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(train_dataloader.dataset)

    # 每20轮打印一次
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}/{n_epochs} , Loss: {epoch_loss:.6f}")

# 模型测试
model.eval()
with torch.no_grad(): # 关闭梯度计算
    test_loss = 0.0
    for inputs, targets in test_dataloader:
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        test_loss += loss.item() * inputs.size(0)

test_avg_loss = test_loss / len(test_dataloader.dataset)
print(f'\n测试集Loss: {test_avg_loss:.6f}')

# ======== 以下部分可视化为模型效果演示，可不用关注 ========
# 生成密集的 x 值
x_dense = np.linspace(-np.pi, np.pi, 500).reshape(-1, 1).astype(np.float32)
x_tensor = torch.from_numpy(x_dense)

model.eval()
with torch.no_grad():
    y_pred = model(x_tensor).numpy()

# 真实函数 sin(x)
y_true = np.sin(x_dense)

# 从 train.csv 读取原始训练数据点
train_df = pd.read_csv('train.csv')
x_train_pts = train_df['x'].values
y_train_pts = train_df['y'].values

import matplotlib.pyplot as plt
plt.figure(figsize=(8, 5))
plt.scatter(x_train_pts, y_train_pts, s=10, alpha=0.6, label='Training data (with noise)')
plt.plot(x_dense, y_true, 'g-', linewidth=2, label='True function sin(x)')
plt.plot(x_dense, y_pred, 'r--', linewidth=2, label='Model prediction')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Fully connected network fitting sin(x)')
plt.legend()
plt.grid(True)
plt.show()