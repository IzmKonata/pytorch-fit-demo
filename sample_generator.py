import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

np.random.seed(42)
torch.manual_seed(42)

# 生成训练数据：在 [-π, π] 区间内均匀采样 200 个点
x_train = np.random.uniform(-np.pi, np.pi, size=(200, 1))
# 目标函数：y = sin(x) + 小噪声
y_train = np.sin(x_train) + 0.1 * np.random.randn(200, 1)

# 生成测试数据：在相同区间均匀采样 100 个点（无噪声，用于评估）
x_test = np.linspace(-np.pi, np.pi, 100).reshape(-1, 1)
y_test = np.sin(x_test)

train_data = np.hstack((x_train, y_train))
pd.DataFrame(train_data, columns=['x', 'y']).to_csv('train.csv', index=False)

test_data = np.hstack((x_test, y_test))
pd.DataFrame(test_data, columns=['x', 'y']).to_csv('test.csv', index=False)

print("数据已生成并保存为 train.csv 和 test.csv")