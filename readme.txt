Weather phenomenon recognition is mainly implemented by invoking large models based on the LAVIS framework. The selected models include: albef_feature_extractor (base), albef_vqa (vqav2), blip_vqa (aokvqa), blip_vqa (okvqa), blip_vqa (vqav2), clip (ViT_B_16), clip (ViT_B_32), clip (ViT_L_14), and ViLT. The operation steps are as follows:

Step 1: Run lavisWMILoop.py
This script is used to call models for weather phenomenon recognition on images.
sourcedir: Used to set the path of the MWI-Dataset database.
toDir: Used to save the recognition results.

Step 2: Run replaceKeyWords.py
This script is used to replace the recognized keywords and classify them into four weather phenomena: sunny, snowy, rainy, and haze. The keyword comparison table is stored in keytable.csv.

Step 3: Run encodePicture.py
This script is used to encode the four weather phenomena. (In this example, 9 models are selected, consistent with those in the paper. The prompts are "What weather is it?" and "sunny, rainy, snowy, hazy".) The encoding table is in weatherTypeId.csv, and the generated results are saved in examples.csv.

Step 4: Run splitExample.py
This script splits the samples in examples.csv into a training set and a test set. The split results are saved in train_set.csv and test_set.csv, with the header rows removed from both files.

Step 5: Run Ensemble Learning Training Scripts
onehotEncoding_blending.py: Used for blending ensemble learning training. The generated model and evaluation results are saved in the model_blending folder (including meta-model and results).
onehotEncoding_k_blending.py: Used for K-blending ensemble learning training. The generated feature extraction model, meta-model, and evaluation results are saved in the model_k_blending folder.
onehotEncoding_voting.py: Used for voting ensemble learning training. The results are saved in the voting folder.

Step 6: Run word_pic.py
This is an evaluation program for sensitivity testing, which is used to evaluate the recognition results of all prompts across all models. The results are saved in all_weather_sta.txt.