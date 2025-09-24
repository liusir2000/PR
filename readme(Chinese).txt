主要基于LAVIS框架调用大模型对天气现象进行识别。选用的模型包括：albef_feature_extractor(base)、albef_vqa(vqav2)、blip_vqa(aokvqa)、blip_vqa(okvqa)、blip_vqa(vqav2)、clip(ViT_B_16)、clip(ViT_B_32)、clip(ViT_L_14)、ViLT。运行步骤：

第一步：lavisWMILoop.py，用于调用模型对图片进行天气现象识别。sourcedir 用于设置MWI-Dataset数据库路径。toDir 用于保存识别结果。

第二步：replaceKeyWords.py，用于替换识别关键字，归类到sunny、snowy、rainy、haze四种天气现象。关键字对照表在keytable.csv。

第三步：encodePicture.py，用于四种天气现象进行编码。（这里示例选定的模型为9个，与论文中保持一致，提示词"What weather is it?"和"sunny, rainy, snowy, hazy"）。编码表在weatherTypeId.csv。生成结果保存在examples.csv。

第四步：splitExample.py，将examples.csv样本进行训练集和测试集的分割，分割结果保存在train_set.csv和test_set.csv，并去除两个文件中的标题行。

第五步：onehotEncoding_blending.py，onehotEncoding_k_blending.py，onehotEncoding_voting.py分别用于blending、K-blending、voting集成学习训练。生成的模型和评估结果分别保存在model_blending（元模型和结果）、model_k_blending（特征提取模型、元模型和结果）和voting（结果）三个文件夹中。

第六步：word_pic.py，敏感性测试的评估程序，用于对所有提示词在所有模型的识别结果进行评估，结果保存在all_weather_sta.txt中。