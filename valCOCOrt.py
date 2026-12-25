from ultralytics import RTDETRMM

model = RTDETRMM('best.pt')
model.cocoval(data='data.yaml',
          split='val',device='0',half=True,
        #   modality='x',
          project='ResTest',
          name='Val')