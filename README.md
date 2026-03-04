# PyTorch 入门教学：用全连接网络拟合函数

本项目包含两个部分：
1. **教学示例** (`model.py`)：演示如何使用 PyTorch 构建全连接网络，拟合带噪声的正弦函数 `sin(x)`，并展示从 CSV 文件加载数据到训练、评估、可视化的完整流程。
2. **编程作业** (`assignment.py`)：提供一个半完成的代码框架，要求学生自行实现模型和训练循环，以拟合函数 `y = x^2`，巩固所学知识。

## 文件结构

```
.
├── model.py               # 教学示例完整代码（拟合 sin(x)）
├── sample_generator.py    # 生成教学示例所需的数据文件 train.csv / test.csv
├── train.csv              # 教学示例训练数据（由 sample_generator.py 生成）
├── test.csv               # 教学示例测试数据（由 sample_generator.py 生成）
├── assignment.py          # 作业框架（包含数据生成、数据加载、测试与可视化，留空模型与训练部分）
├── assignment_train.csv   # 作业训练数据（运行 assignment.py 自动生成）
└── assignment_test.csv    # 作业测试数据（运行 assignment.py 自动生成）
```

## 环境要求

- Python 3.7+
- PyTorch 1.8+
- NumPy
- Pandas
- Matplotlib

## 快速开始

### 1. 运行教学示例

生成示例数据（如果已存在可跳过）：
```bash
python sample_generator.py
```

运行教学模型：
```bash
python model.py
```
该脚本会：
- 读取 `train.csv` 和 `test.csv`
- 定义全连接网络
- 训练模型并输出损失
- 绘制训练损失曲线和拟合效果图

### 2. 完成作业

直接运行作业框架（会生成数据，但模型和训练部分需自行填写）：
```bash
python assignment.py
```

作业要求详见下文。

## 教学示例 `model.py` 介绍

`model.py` 是一个完整的 PyTorch 入门示例，包含以下关键步骤：

- **数据准备**：使用 `pandas` 读取 CSV 文件，自定义 `Dataset` 类，并通过 `DataLoader` 批量加载数据。
- **模型定义**：构建一个简单的全连接网络（1→10→10→1），使用 ReLU 激活函数。
- **训练循环**：设定损失函数（MSELoss）和优化器（Adam），迭代多个 epoch 更新参数，并记录损失。
- **评估与可视化**：在测试集上计算均方误差，并绘制训练数据、真实函数 `sin(x)` 和模型预测曲线的对比图，以及训练损失下降曲线。

学员可通过阅读此代码熟悉 PyTorch 的基本工作流程，为完成作业打下基础。

## 作业 `assignment.py` 介绍与要求

作业目标：用全连接网络拟合函数 `y = x^2`。

代码框架已提供以下部分：
- 生成带噪声的训练数据（保存为 `assignment_train.csv`）和无噪声的测试数据（保存为 `assignment_test.csv`）。
- 自定义 `Dataset` 类及 `DataLoader` 的创建。
- 测试评估代码（计算测试集 MSE）。
- 可视化代码（绘制训练数据散点、真实函数曲线和模型预测曲线）。

**需要学员自行完成的部分**：
1. **模型定义**：在 `MyModel` 类中搭建合适的全连接网络（可参考 `model.py`，但鼓励尝试不同的层数和神经元数）。
2. **训练循环**：设置损失函数和优化器，编写训练代码，并建议每若干轮打印一次损失。

提示：
- 输入维度为 1，输出维度为 1，中间可包含若干隐藏层。
- 损失函数推荐 `nn.MSELoss()`，优化器可选用 `Adam` 或 `SGD`。
- 建议训练不少于 100 个 epoch。

完成后的代码应能顺利运行至最后，并输出测试集 MSE 及拟合效果图。
