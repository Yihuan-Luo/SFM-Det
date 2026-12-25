from ultralytics import YOLOMM

model = YOLOMM('best.pt')
model.val(data='data.yaml',
          split='test',device='1',
        #   modality='x',模态消融参数 非必要不得开启
          project='ResTest',
          name='Val')