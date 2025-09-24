import os

# 更新后的天气类型映射字典
WEATHER_MAPPING = {
    'sunny': 'sunny',
    'haze': 'haze',
    'foggy': 'haze',
    'cloudy': 'haze',
    'snowy': 'snowy',
    'rainy': 'rainy',
    'snowing': 'snowy',
    'rain': 'rainy',
    'winter': 'snowy',
    'snow': 'snowy',
    'cold': 'sunny',
    'clear': 'sunny',
    'partly cloudy': 'sunny',
    'overcast': 'haze',
    'clear and sunny': 'sunny',
    'fall': 'haze',
    'sunny and cold': 'sunny',
    'hazy': 'haze',
    'cold and snowy': 'snowy',
    'hot': 'sunny',
    'windy': 'sunny',
    'flood': 'rainy',
    'stormy': 'rainy',
    'autumn': 'haze',
    'it is snowing': 'snowy',
    'night': 'snowy',
    'spring': 'rainy',
    'cold and clear': 'sunny',
    'sunny and clear': 'sunny',
    'sunset': 'haze',
    'clear and cold': 'sunny',
    'cool': 'rainy',
    'dark': 'rainy',
    'rainbow': 'sunny',
    'storm': 'rainy',
    'sunny with clouds': 'sunny',
    'tropical': 'sunny',
    'warm': 'sunny',
    'fog': 'haze',
    'raining': 'rainy',
    'thunderstorm': 'snowy',
    'no rain': 'sunny',
    'overcast and cold': 'haze',
    'it is raining': 'rainy',
    'snowy and cold': 'snowy',
    'cold and overcast': 'haze',
    'sun': 'sunny',
    'clouds': 'haze'
}

def process_files():
    results = []
    loopresult_dir = os.path.join(os.getcwd(), 'loopresult')
    output_file = os.path.join(os.getcwd(), 'all_weather_sta.txt')
    unknown_predictions = []
    
    for filename in os.listdir(loopresult_dir):
        if filename.startswith('MWI_') and filename.endswith('.txt'):
            filename_part = filename[4:-4]
            parts = filename_part.split('_')
            if len(parts) < 2:
                print(f"文件名格式错误: {filename}")
                continue

            model_name = '_'.join(parts[:-1])
            prompt_type = parts[-1]

            filepath = os.path.join(loopresult_dir, filename)
            correct = 0
            total = 0
            class_stats = {
                'sunny': {'TP': 0, 'FP': 0, 'FN': 0},
                'haze': {'TP': 0, 'FP': 0, 'FN': 0},
                'snowy': {'TP': 0, 'FP': 0, 'FN': 0},
                'rainy': {'TP': 0, 'FP': 0, 'FN': 0}
            }

            with open(filepath, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    
                    parts = line.split(',')
                    if len(parts) < 3:
                        continue
                    true_label = parts[1].strip()
                    raw_pred = parts[2].strip()
                    
                    # 映射预测结果
                    mapped_pred = WEATHER_MAPPING.get(raw_pred, None)
                    if mapped_pred is None:
                        unknown_predictions.append([raw_pred, filename])
                        continue
                    
                    # 更新统计信息
                    total += 1
                    if true_label == mapped_pred:
                        correct += 1
                    
                    # 更新每个类别的TP/FP/FN
                    for weather_class in class_stats:
                        if true_label == weather_class:
                            if mapped_pred == weather_class:
                                class_stats[weather_class]['TP'] += 1
                            else:
                                class_stats[weather_class]['FN'] += 1
                        else:
                            if mapped_pred == weather_class:
                                class_stats[weather_class]['FP'] += 1

            # 计算指标
            accuracy = correct / total if total > 0 else 0.0
            
            # 初始化宏平均指标
            macro_precision, macro_recall, macro_f1 = 0.0, 0.0, 0.0
            valid_classes = 0
            
            # 计算每个类别的指标并累加
            for weather_class in class_stats:
                tp = class_stats[weather_class]['TP']
                fp = class_stats[weather_class]['FP']
                fn = class_stats[weather_class]['FN']
                
                # 计算Precision
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                # 计算Recall
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                # 计算F1
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
                
                macro_precision += precision
                macro_recall += recall
                macro_f1 += f1
                valid_classes += 1
            
            # 计算宏平均
            if valid_classes > 0:
                macro_precision /= valid_classes
                macro_recall /= valid_classes
                macro_f1 /= valid_classes
            
            results.append((
                model_name,
                prompt_type,
                accuracy,
                macro_precision,
                macro_recall,
                macro_f1
            ))

    # 写入结果文件
    with open(output_file, 'w') as f_out:
        f_out.write("ModelName,PromptType,Accuracy,P,R,F1\n")
        for item in results:
            f_out.write(f"{item[0]},{item[1]},{item[2]:.4f},{item[3]:.4f},{item[4]:.4f},{item[5]:.4f}\n")
    
    return unknown_predictions

if __name__ == "__main__":
    unknown_entries = process_files()
    if unknown_entries:
        print("\n发现未知预测结果词：")
        for entry in unknown_entries:
            print(f"预测词 '{entry[0]}' 在文件 {entry[1]} 中")