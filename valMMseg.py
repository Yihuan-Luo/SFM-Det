import os
from ultralytics import YOLOMM

# CUDA 设备控制
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

model = YOLOMM('best.pt')
data = 'data_SEG.yaml'
model.val(data=data,
          split='test',device='0',
        #   modality='x',
          project='ResTest',
          name='Val')