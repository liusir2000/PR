# -*- coding: utf-8 -*-
"""
Created on Wed Apr  9 09:43:55 2025

@author: liudo
"""
from PIL import Image
from lavis.models import load_model_and_preprocess
import torch
import os
from transformers import ViltProcessor, ViltForQuestionAnswering

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def writelog(linestr):
    if os.path.exists(resultfile):
        with open(resultfile,'a') as f:
            f.write(linestr+'\n')
    else:
        with open(resultfile,'w') as f:
            f.write(linestr+'\n') 
            
            
#9--------albef_feature_extractor-------base------------------------ 
def getTQ_albef_feature_extractor_base(filename):
    raw_image = Image.open(filename).convert('RGB')
    image = vis_processors["eval"](raw_image).unsqueeze(0).to(device) 
    similarities = []
    for desc in weather_descriptions:
        text_input = txt_processors["eval"](desc)
        sample = {"image": image, "text_input": [text_input]}    
        features_image = model.extract_features(sample, mode="image")
        features_text = model.extract_features(sample, mode="text")
        similarity = features_image.image_embeds_proj[:,0,:] @ features_text.text_embeds_proj[:,0,:].t()
        similarities.append(similarity)
    best_match_idx = torch.argmax(torch.tensor(similarities)).item()
    best_match_class = weather_classes[best_match_idx]
    return best_match_class
            
def getTQ_clip_general(filename, texts):
    raw_image = Image.open(filename).convert("RGB")
    image = vis_processors["eval"](raw_image).unsqueeze(0).to(device)

    # 使用 txt_processors 处理文本，而不是直接调用 model.tokenize
    text_descriptions = [f"a photo of {t} weather." for t in texts]
    
    # 方法1: 逐个处理文本并计算相似度
    similarities = []
    for text_desc in text_descriptions:
        text_input = txt_processors["eval"](text_desc)
        sample = {"image": image, "text_input": [text_input]}
        
        with torch.no_grad():
            features = model.extract_features(sample)
            similarity = features.image_embeds_proj @ features.text_embeds_proj.t()
            similarities.append(similarity.item())
    
    best_match_idx = torch.argmax(torch.tensor(similarities)).item()
    return texts[best_match_idx]
#5--------albef_vqa-------vqav2------------------------ 
def getTQ_albef_vqa_vqav2(filename):
    question = txt_processors["eval"](questionStr)
    raw_image = Image.open(filename).convert('RGB')
    image = vis_processors["eval"](raw_image).unsqueeze(0).to(device)  
    answer_list = ["sunny", "rainy", "cloudy", "foggy", "haze", "snowy"]
    answer = model.predict_answers(
        samples={"image": image, "text_input": question},
        answer_list=answer_list,
        inference_method="rank"
    )
    return answer[0]

#4--------blip_vqa-------aokvqa------------------------
def getTQ_blip_vqa_aokvqa(filename):
    question = txt_processors["eval"](questionStr)
    raw_image = Image.open(filename).convert('RGB')
    image = vis_processors["eval"](raw_image).unsqueeze(0).to(device) 
    answer = model.predict_answers({"image": image, "text_input": question}, inference_method="generate")
    return answer[0]

#3--------blip_vqa-------okvqa------------------------
def getTQ_blip_vqa_okvqa(filename):
    question = txt_processors["eval"](questionStr) 
    raw_image = Image.open(filename).convert('RGB')
    image = vis_processors["eval"](raw_image).unsqueeze(0).to(device)
    answer = model.predict_answers({"image": image, "text_input": question}, inference_method="generate")
    return answer[0]

#2--------vilt-b32-finetuned-vqa-------------------------------------
def getTQ_vilt_b32_finetuned_vqa(filename):
    question = questionStr  
    raw_image = Image.open(filename).convert('RGB')
    inputs = processor(
        raw_image, 
        question, 
        return_tensors="pt",  
        truncation=True,
        padding=True
    ).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    predicted_class_idx = logits.argmax(-1).item()
    
    answer = model.config.id2label[predicted_class_idx]
    return answer

#1--------blip_vqa-------vqav2------------------------
def getTQ_blip_vqa_vqav2(filename):
    question = txt_processors["eval"](questionStr)  
    raw_image = Image.open(filename).convert('RGB')
    image = vis_processors["eval"](raw_image).unsqueeze(0).to(device)        
    answer = model.predict_answers({"image": image, "text_input": question}, inference_method="generate")
    return answer[0]

if __name__=='__main__':
    sourcedir = r'./testImg'
    toDir = r'./loopresult'
    os.makedirs(toDir,exist_ok=True)    
    modelnames0 = [
        [1,'MWI_blip_vqa_vqav2_'],
        [2,'MWI_vilt_b32_finetuned_vqa_'],
        [3,'MWI_blip_vqa_okvqa_'],
        [4,'MWI_blip_vqa_aokvqa_'],
        [5,'MWI_albef_vqa_vqav2_']
        ]
    for modelname in modelnames0:
        resultstr = modelname[1]
        print('************************')
        print(resultstr)
        print('************************')
        #1--------blip_vqa-------vqav2------------------------
        if modelname[0] == 1:
            model, vis_processors, txt_processors = load_model_and_preprocess(
                name="blip_vqa", 
                model_type="vqav2", 
                is_eval=True,device = device
            ) 
        #2--------vilt-b32-finetuned-vqa-------------------------------------    
        if modelname[0] == 2:
            processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
            model = ViltForQuestionAnswering.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
            model = model.to(device)
        #3--------blip_vqa-------okvqa------------------------
        if modelname[0] == 3:
            model, vis_processors, txt_processors = load_model_and_preprocess(
                name="blip_vqa",  
                model_type="okvqa", 
                is_eval=True,device = device
            )
        #4--------blip_vqa-------aokvqa------------------------
        if modelname[0] == 4:
            model, vis_processors, txt_processors = load_model_and_preprocess(
                name="blip_vqa", 
                model_type="aokvqa",  
                is_eval=True,device = device
            )
        #5--------albef_vqa-------vqav2------------------------ 
        if modelname[0] == 5:
            model, vis_processors, txt_processors = load_model_and_preprocess(
                name="albef_vqa",  
                model_type="vqav2",  
                is_eval=True,device = device
            )              
            
        questions = [["What weather is it?",'IsIt.txt'],
                      ["What is the weather condition in this image?",'conditionInImage.txt'],
                      ["What weather?","WhatWeather.txt"],
                      ["Weather?","Weather.txt"],
                      ["What weather is this？",'IsThisdaWenHao.txt'],
                      ["What weather is this?",'IsThis.txt'],
                      ["WHAT WEATHER IS THIS?",'IsThisCaption.txt'],
                      ["What weather balabala?",'balabala.txt']]
        for question in questions:
            resultfile = os.path.join(toDir,resultstr  + question[1])
            questionStr = question[0]
            for root, dirs, files in os.walk(sourcedir, topdown=False):
                for name in files:
                    afilename = os.path.join(root, name)
                    if modelname[0]==1:
                        tq = getTQ_blip_vqa_vqav2(afilename)
                    if modelname[0]==2:
                        tq = getTQ_vilt_b32_finetuned_vqa(afilename)
                    if modelname[0]==3:
                        tq = getTQ_blip_vqa_okvqa(afilename)
                    if modelname[0]==4:
                        tq = getTQ_blip_vqa_aokvqa(afilename)
                    if modelname[0]==5:
                        tq = getTQ_albef_vqa_vqav2(afilename)                        
                    linestr = name+','+name.split('-')[0].lower()+','+ tq
                    writelog(linestr)        
                    print(linestr)
     
    
    modelnames1 = [
        [6,'MWI_clip_ViT_B_32_'],
        [7,'MWI_clip_ViT_B_16_'],
        [8,'MWI_clip_ViT_L_14_'],
        [9,'MWI_albef_feature_extractor_base_']
        ] 
    
    textss = [
             [["snowy","haze","foggy","cloudy","rainy","sunny"],'class6Upset'],
             [["sunny", "rainy", "foggy", "haze", "snowy"],'class5'],
             [["sunny", "rainy", "haze", "snowy"],'class4haze'],
             [["sunny", "rainy", "foggy", "snowy"],'class4foggy'],
             [["sunny", "rainy", "cloudy", "foggy", "haze", "snowy","sun","rain","fog","snowing"],'class10']
             ]  
    
    for modelname in modelnames1:
        resultstr = modelname[1]  
        if modelname[0]==6:
            model, vis_processors, txt_processors = load_model_and_preprocess(
                name="clip",
                model_type="ViT-B-32",
                is_eval=True,
                device = device
            )

        if modelname[0]==7:
            model, vis_processors, txt_processors = load_model_and_preprocess(
                name="clip",
                model_type="ViT-B-16",
                is_eval=True,
                device = device
            )           
            
        if modelname[0]==8:
            model, vis_processors, txt_processors = load_model_and_preprocess(
                name="clip",
                model_type="ViT-L-14",
                is_eval=True,
                device = device
            )  
            
        if modelname[0]==9:
            model, vis_processors, txt_processors = load_model_and_preprocess(
                name="albef_feature_extractor",
                model_type="base",
                is_eval=True,
                device = device
            )           
          
        for texts in textss:
            weather_descriptions = []
            weather_classes = texts[0]        
            for aweather in texts[0]:
                weather_descriptions.append('This is an image of '+aweather+' weather.')
            resultfile = os.path.join(toDir,resultstr  + texts[1]+'.txt')
            for root, dirs, files in os.walk(sourcedir, topdown=False):
                for name in files:
                    afilename = os.path.join(root, name)                    
                    if modelname[0] in [6, 7, 8]:  # CLIP 模型
                        tq = getTQ_clip_general(afilename, texts[0])            
                    if modelname[0]==9:  # ALBEF 模型
                        tq = getTQ_albef_feature_extractor_base(afilename)
                    linestr = name+','+name.split('-')[0].lower()+','+ tq
                    writelog(linestr)        
                    print(linestr)