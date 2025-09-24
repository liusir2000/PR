import numpy as np
import os
from sklearn.metrics import precision_score, recall_score, f1_score

def load_predictions(filepath):
    """
    从文件中加载9个模型的预测标签（而不是onehot），以及真实值。
    假设文件中格式: id, ..., code, label
    code 是 9 位字符串，每位是0-3
    """
    model_preds = []
    labels = []
    with open(filepath, 'r') as f:
        for line in f:
            _, _, code, label = line.strip().split(',')
            codes = '%09d' % int(code)
            model_preds.append([int(c) for c in codes])
            labels.append(int(label))
    return np.array(model_preds), np.array(labels)

def majority_vote(predictions):
    """
    对每一行的9个模型预测结果做投票
    """
    final_preds = []
    for preds in predictions:
        values, counts = np.unique(preds, return_counts=True)
        final_preds.append(values[np.argmax(counts)])
    return np.array(final_preds)

os.makedirs('./voting',exist_ok=True)
# 加载测试集
test_preds, test_labels = load_predictions("test_set.csv")

# Voting
final_predictions = majority_vote(test_preds)

# 计算指标
accuracy = (final_predictions == test_labels).sum() / test_labels.shape[0]
precision = precision_score(test_labels, final_predictions, average='macro')
recall = recall_score(test_labels, final_predictions, average='macro')
f1 = f1_score(test_labels, final_predictions, average='macro')

print(f"测试准确率: {accuracy * 100:.2f}%")
print(f"查准率: {precision:.4f}")
print(f"查全率: {recall:.4f}")
print(f"F1分数: {f1:.4f}")

# 保存结果
with open("./voting/result_voting.txt", "w") as f:
    f.write("样本编号 预测值 真实值\n")
    for i, (p, a) in enumerate(zip(final_predictions, test_labels)):
        f.write(f"{i} {p} {a}\n")
print("测试结果已保存至 result_voting.txt")
