import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import KFold

# 设备设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 数据转换函数
def convert_to_onehot(codes):
    """将9位天气编码转换为36维one-hot向量"""
    code_str = str(codes).zfill(9)
    if len(code_str) != 9:
        raise ValueError("输入编码的长度必须为9！")
    
    codes = [int(char) for char in code_str]
    onehot_matrix = np.eye(4)[codes].flatten()
    return onehot_matrix

def convert_label_to_onehot(label):
    """将标签转换为4维one-hot向量"""
    label = int(label)
    if label < 0 or label > 3:
        raise ValueError("标签值必须在0到3之间！")
    return np.eye(4)[label]

# 数据加载函数
def load_data(filepath):
    """从文件中加载数据"""
    inputs = []
    labels = []
    raw_codes = []
    raw_labels = []
    
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 4:
                continue
                
            code = parts[2]
            label = parts[3]
            
            try:
                onehot_vector = convert_to_onehot(code)
                onehot_label = convert_label_to_onehot(label)
                inputs.append(onehot_vector)
                labels.append(onehot_label)
                raw_codes.append(code)
                raw_labels.append(int(label))
            except ValueError as e:
                print(f"数据错误跳过: {line.strip()}, 错误: {str(e)}")
    
    return (torch.tensor(inputs, dtype=torch.float32), 
            torch.tensor(labels, dtype=torch.float32),
            raw_codes, 
            raw_labels)

# Stacking训练数据生成函数
def generate_stacking_train_data(codes, labels, k=10):
    """构造stacking所需的OOF特征"""
    n_samples = len(codes)
    all_preds = np.zeros((n_samples, 4))  # 每个样本4维预测
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    
    # 创建索引数组
    indices = np.arange(n_samples)
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(indices)):
        print(f"Fold {fold + 1}/{k}")
        # 使用列表推导获取数据
        train_codes = [codes[i] for i in train_idx]
        train_labels = [labels[i] for i in train_idx]
        val_codes = [codes[i] for i in val_idx]
        
        # 构造训练数据
        x_train = torch.tensor(
            [convert_to_onehot(code) for code in train_codes], 
            dtype=torch.float32
        ).to(device)
        
        y_train = torch.tensor(
            [convert_label_to_onehot(label) for label in train_labels],
            dtype=torch.float32
        ).to(device)
        
        # 初始化并训练基模型（输入维度36）
        base_model = BaseModel(input_dim=36).to(device)
        optimizer = optim.Adam(base_model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        # 训练基模型
        for epoch in range(100):
            base_model.train()
            optimizer.zero_grad()
            output = base_model(x_train)
            loss = criterion(output, y_train)
            loss.backward()
            optimizer.step()
        
        # 生成OOF预测
        x_val = torch.tensor(
            [convert_to_onehot(code) for code in val_codes],
            dtype=torch.float32
        ).to(device)
        
        base_model.eval()
        with torch.no_grad():
            val_preds = base_model(x_val).cpu().numpy()
        
        # 存储预测结果
        all_preds[val_idx] = val_preds
    
    # 创建元模型的训练数据
    oof_inputs = torch.tensor(all_preds, dtype=torch.float32)
    labels_onehot = torch.tensor(
        [convert_label_to_onehot(l) for l in labels],
        dtype=torch.float32
    )
    
    return oof_inputs.to(device), labels_onehot.to(device)

# 基模型定义（用于处理原始输入）
class BaseModel(nn.Module):
    def __init__(self, input_dim=36):
        super(BaseModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 4)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # 展平输入
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)
        return x

# 元模型定义（用于处理基模型预测）
class MetaModel(nn.Module):
    def __init__(self, input_dim=4):
        super(MetaModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 4)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)
        return x

# 主程序
if __name__ == "__main__":
    os.makedirs('./model_k_blending',exist_ok=True)
    # 加载训练数据
    train_file = "train_set.csv"
    _, _, codes, raw_labels = load_data(train_file)
    
    # 生成Stacking训练数据（基模型预测）
    inputs, labels = generate_stacking_train_data(codes, raw_labels, k=5)
    
    # 初始化元模型（输入维度4）
    meta_model = MetaModel(input_dim=4).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(meta_model.parameters(), lr=0.001)

    # 训练元模型
    epochs = 100
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = meta_model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}")

    print("元模型训练完成！")
    torch.save(meta_model.state_dict(), "./model_k_blending/weather_meta_model_K.pth")

    # 训练最终基模型（用于测试集特征提取）
    print("训练最终基模型用于测试集特征提取...")
    full_train_inputs = torch.tensor(
        [convert_to_onehot(code) for code in codes],
        dtype=torch.float32
    ).to(device)
    
    full_train_labels = torch.tensor(
        [convert_label_to_onehot(l) for l in raw_labels],
        dtype=torch.float32
    ).to(device)
    
    final_base_model = BaseModel(input_dim=36).to(device)
    base_optimizer = optim.Adam(final_base_model.parameters(), lr=0.001)
    
    # 训练基模型
    for epoch in range(100):
        base_optimizer.zero_grad()
        outputs = final_base_model(full_train_inputs)
        loss = criterion(outputs, full_train_labels)
        loss.backward()
        base_optimizer.step()

    torch.save(final_base_model.state_dict(), "./model_k_blending/weather_meta_model_K_feature.pth")
    
    # 加载测试数据
    test_file = "test_set.csv"
    test_inputs, test_labels, test_codes, test_raw_labels = load_data(test_file)
    test_inputs = test_inputs.to(device)
    
    # 使用基模型获取测试集特征
    final_base_model.eval()
    with torch.no_grad():
        test_features = final_base_model(test_inputs)
    
    # 使用元模型进行预测
    meta_model.eval()
    with torch.no_grad():
        test_outputs = meta_model(test_features)
        predicted = torch.argmax(test_outputs, dim=1).cpu().numpy()
        actual = torch.argmax(test_labels, dim=1).cpu().numpy()

    # 计算指标
    accuracy = (predicted == actual).sum() / actual.shape[0]
    precision = precision_score(actual, predicted, average='macro')
    recall = recall_score(actual, predicted, average='macro')
    f1 = f1_score(actual, predicted, average='macro')

    print(f"测试准确率: {accuracy * 100:.2f}%")
    print(f"查准率: {precision:.4f}")
    print(f"查全率: {recall:.4f}")
    print(f"F1分数: {f1:.4f}")

    # 保存结果
    with open("./model_k_blending/result_stacking.txt", "w") as f:
        f.write("编码,预测值,真实值\n")
        for i, (code, p, a) in enumerate(zip(test_codes, predicted, actual)):
            f.write(f"{code},{p},{a}\n")
    print("测试结果已保存")
