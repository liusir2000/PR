# -*- coding: utf-8 -*-
"""
Created on Wed Apr 16 08:57:20 2025

@author: liudo
"""

import pandas as pd
import os

adir = './loopresult'
todir = './loopreplaced'
os.makedirs(todir,exist_ok=True)
keyTable = 'keytable.csv'
keydf = pd.read_csv(keyTable,names=['keyName','weatherTpye'])

names = ['filename','WMI','weaType']
for file in os.listdir(adir):
    afile = os.path.join(adir,file)
    adf = pd.read_csv(afile,names=names)
    for keys in keydf.keyName.values:
        atype = keydf[keydf.keyName==keys].weatherTpye.values[0]
        print(atype)        
        adf['weaType'] = adf['weaType'].replace(keys.strip(),atype.strip())
    anewfile = os.path.join(todir,file)
    adf.to_csv(anewfile)
