# -*- coding: utf-8 -*-
"""
Created on Wed Apr 16 08:57:20 2025

@author: liudo
"""

import pandas as pd
import os


adir = './replaced'
files = ['MWI_albef_feature_extractor_base',
         'MWI_albef_vqa_vqav2',
         'MWI_blip_vqa_aokvqa',
         'MWI_blip_vqa_okvqa',
         'MWI_blip_vqa_vqav2',
         'MWI_clip_ViT_B_16',
         'MWI_clip_ViT_B_32',
         'MWI_clip_ViT_L_14',
         'MWI_vilt_b32_finetuned_vqa']
dfs = []

weaIdFile = 'weatherTypeId.csv'
weaIdDf = pd.read_csv(weaIdFile,names=['weatherType','id'])

for file in files:
    afile = os.path.join(adir,file+'.txt')
    df = pd.read_csv(afile)
    dfs.append(df)

codes = []
WMItypesCode = []

for picfilename in dfs[0].filename.values:

    acode = []
    for i in range(len(dfs)):
        weaType = dfs[i][dfs[i].filename == picfilename].weaType.values[0]
        weaId = str(weaIdDf[weaIdDf.weatherType==weaType].id.values[0])
        acode.append(weaId)
    codes.append(''.join(acode))
    wmiType = picfilename.split('-')[0].lower()
    wmiTypeId = str(weaIdDf[weaIdDf.weatherType==wmiType].id.values[0])    
    WMItypesCode.append(wmiTypeId)

saveDf = pd.DataFrame([])
saveDf['filename'] = dfs[0].filename.values
saveDf['encode'] = codes
saveDf['WMItypeCode'] = WMItypesCode

saveDf.to_csv('examples.csv')

