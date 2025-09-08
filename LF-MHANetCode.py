# -*- coding: utf-8 -*-
import torch
import scipy.io as sio
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, train_test_split
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime
from visdom import Visdom
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward
# 初始化Visdom
viz = Visdom()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
Tseed = 3
Nseed = 0
torch.manual_seed(Tseed)
np.random.seed(Nseed)
start_time = datetime.now()
# 此处修改数据集Change Dataset Here

# 此为SAD不平衡数据集，通道数30 SAD unbalanced channel 30
data_name = 'unbalanced_dataset.mat'

# 此为seedvig，通道数17 seedvig channel 17
#data_name = 'SEED_VIG.mat'
class LearnableWeightFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.5))  # 可学习权重
        self.beta = nn.Parameter(torch.tensor(0.5))  # 可学习权重

    def forward(self, x, envelope):
        # 使用sigmoid约束权重范围
        alpha = torch.sigmoid(self.alpha)
        beta = torch.sigmoid(self.beta)


        return alpha * x + beta * envelope


class HilbertTransform(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        """输入x形状: (batch, channels, 1, time_length)"""
        x = x.squeeze(-2)  # 移除空间维度 -> (batch, channels, time)
        X = torch.fft.fft(x, dim=-1)  # 沿时间维度FFT

        N = x.size(-1)
        mask = torch.zeros_like(X)
        mask[..., :(N + 1) // 2] = 1  # 保留正频率分量

        analytic_signal = torch.fft.ifft(X * mask, dim=-1)
        envelope = torch.abs(analytic_signal)  # 计算包络

        return envelope.unsqueeze(-2)  # 恢复维度 -> (batch, channels, 1, time)

class MultiHeadSEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16, num_heads=5):
        """
        多头通道注意力机制模块
        :param in_channels: 输入的通道数
        :param reduction: 压缩比例
        :param num_heads: 注意力头的数量
        """
        super(MultiHeadSEBlock, self).__init__()
        assert in_channels % num_heads == 0, "通道数必须能被注意力头数量整除"
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads  # 每个头的通道数
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        self.conv1 = nn.Conv2d(self.head_dim, self.head_dim // reduction, kernel_size=1, bias=False)  # 降维
        self.relu = nn.ReLU(inplace=True)  # ReLU 激活
        self.conv2 = nn.Conv2d(self.head_dim // reduction, self.head_dim, kernel_size=1, bias=False)  # 恢复维度
        self.sigmoid = nn.Sigmoid()  # Sigmoid 激活生成权重

    def forward(self, x):
        b, c, h, w = x.size()  # 获取输入维度
        # 分割通道为多个头
        x_split = x.view(b * self.num_heads, self.head_dim, h, w)  # 将通道分为多个头，每个头作为一个批次
        # 对每个头进行操作
        y = self.global_avg_pool(x_split)  # 全局平均池化，形状 [b*num_heads, head_dim, 1, 1]
        y = self.conv1(y)  # 降维
        y = self.relu(y)
        y = self.conv2(y)  # 恢复维度
        y = self.sigmoid(y)  # 生成注意力权重
        # 将注意力权重应用到输入张量
        x_split = x_split * y  # 对每个头的特征加权
        # 恢复形状
        x_out = x_split.view(b, c, h, w)  # 合并所有头
        return x_out

#if using SAD, sampleChannel=30, if using SEED-VIG, sampleChannel=17
#if using SAD, MultiHeadSEBlock(reduction=5), if using SEED-VIG, MultiHeadSEBlock(reduction=2)
class LF_MHANet(nn.Module):
    def __init__(self, classes=2, sampleChannel=30, sampleLength=384, N1=10, d=2, kernelLength=64):
        super().__init__()
        # 原始结构
        self.pointwise = nn.Conv2d(1, N1, (sampleChannel, 1))
        self.depthwise = nn.Conv2d(N1, d * N1, (1, kernelLength), groups=N1)
        self.fusion = LearnableWeightFusion()
        # 新增模块
        self.hilbert = HilbertTransform()

        # 后续结构保持不变
        self.activ = nn.ReLU()
        self.batchnorm = nn.BatchNorm2d(d * N1, track_running_stats=False)
        self.se=MultiHeadSEBlock(in_channels=d * N1, reduction=5, num_heads=2)#if using SAD, MultiHeadSEBlock(reduction=5), if using SEED-VIG, MultiHeadSEBlock(reduction=2)
        self.GAP = nn.AvgPool2d((1, sampleLength - kernelLength + 1))
        self.fc = nn.Linear(d * N1, classes)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        x = self.pointwise(x)  # [BS, N1, 1, T]
        x = self.depthwise(x)  # [BS, d*N1, 1, T-kernel+1]


        x = self.activ(x)
        x = self.batchnorm(x)
        # 希尔伯特变换特征增强
        envelope = self.hilbert(x)  # 提取包络特征
        # x = x + envelope  # 特征融合
        x = self.fusion(x, envelope)  # 替代原始加法

        x=self.se(x)

        x = self.GAP(x)  # [BS, d*N1, 1, 1]
        x = x.view(x.size(0), -1)  # 展平
        x = self.fc(x)
        return self.softmax(x)


def load_sadt():
    data = sio.loadmat(data_name)
    x = data['EEGsample']
    y = data['substate'].flatten().astype(np.int64)
    subjects = data['subindex'].flatten().astype(np.int64)
    x_tensor = torch.from_numpy(x).unsqueeze(1).to(device)
    y_tensor = torch.from_numpy(y).to(device)
    return x_tensor, y_tensor, subjects


def cross_subject_validation():
    X, y, subjects = load_sadt()
    lr = 1e-3
    batch_size = 64
    max_epochs = 100  # 设置最大epoch数
    patience = 10  # 早停耐心值，即连续多少个epoch验证集性能不提升就停止训练
    results_acc = []
    results_f1 = []
    logo = LeaveOneGroupOut()

    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=subjects)):
        # 划分训练集和验证集（90%训练，10%验证）
        train_idx, val_idx = train_test_split(train_idx, test_size=0.1, random_state=42)

        X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
        y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

        # 创建数据加载器
        train_loader = DataLoader(TensorDataset(X_train.double(), y_train),
                                  batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val.double(), y_val),
                                batch_size=batch_size, shuffle=False)

        # 初始化模型和优化器
        model = LF_MHANet().double().to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = torch.nn.NLLLoss()

        # 初始化Visdom窗口（每个被试独立窗口）
        viz.line([[0, 0]], [0], win=f'loss_fold{fold + 1}',
                 opts=dict(title=f'Fold {fold + 1} Loss', legend=['train', 'val']))
        viz.line([[0, 0]], [0], win=f'acc_fold{fold + 1}',
                 opts=dict(title=f'Fold {fold + 1} Accuracy', legend=['train', 'val']))

        best_val_acc = 0.0
        best_epoch = 0
        no_improve = 0  # 记录验证集性能没有提升的epoch数

        for epoch in range(max_epochs):
            # 训练阶段
            model.train()
            train_loss, train_correct, total = 0.0, 0, 0
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                train_correct += (predicted == labels).sum().item()

            # 验证阶段
            model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item() * inputs.size(0)
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()

            # 计算指标
            train_loss = train_loss / total
            train_acc = train_correct / total
            val_loss = val_loss / val_total
            val_acc = val_correct / val_total

            # 更新Visdom
            viz.line([[train_loss, val_loss]], [epoch + 1], win=f'loss_fold{fold + 1}', update='append')
            viz.line([[train_acc, val_acc]], [epoch + 1], win=f'acc_fold{fold + 1}', update='append')

            print(f'Epoch [{epoch + 1}/{max_epochs}] | '
                  f'Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | '
                  f'Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}')

            # 早停机制
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                no_improve = 0
                # 保存最佳模型
                torch.save(model.state_dict(), f'best_model_fold{fold + 1}.pth')
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(
                        f'Early stopping at epoch {epoch + 1}, best epoch was {best_epoch + 1} with val acc {best_val_acc:.4f}')
                    break

        # 测试阶段（加载最佳模型）
        model.load_state_dict(torch.load(f'best_model_fold{fold + 1}.pth'))
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test.double())
            preds = test_outputs.argmax(dim=1).cpu().numpy()
            true_labels = y_test.cpu().numpy()
            acc = accuracy_score(true_labels, preds)
            f1 = f1_score(true_labels, preds, average='weighted')
            results_acc.append(acc)
            results_f1.append(f1)
            print(f'Subject {subjects[test_idx[0]]} Test Acc: {acc:.4f}, F1: {f1:.4f}')

    # 最终结果输出
    print("数据集为：", data_name)
    print("最大epochs：", max_epochs)
    print("早停耐心值：", patience)
    print("batchs：", batch_size)
    print("lr：", lr)
    current_time = datetime.now()
    print("开始时间：", start_time)
    print("当前时间：", current_time)
    print(f'Mean Accuracy: {np.mean(results_acc):.4f}')
    print(f'Mean F1 Score: {np.mean(results_f1):.4f}')
    print('Individual Accuracies:')
    for subj, acc in zip(np.unique(subjects), results_acc):
        print(f'Subject {subj}: {acc:.4f}')
    print('Individual F1 Scores:')
    for subj, f1 in zip(np.unique(subjects), results_f1):
        print(f'Subject {subj}: {f1:.4f}')
    variance_acc = np.var(results_acc)
    print(f'Variance of all accuracies: {variance_acc:.4f}')
    variance_f1 = np.var(results_f1)
    print(f'Variance of all F1 scores: {variance_f1:.4f}')
    print("torch种子：", Tseed)
    print("np种子：", Nseed)


if __name__ == '__main__':
    cross_subject_validation()
