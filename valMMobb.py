# 这是提供 参考示例的 YOLOMM OBB 验证器使用方法
# 按必须按照你的需求来更改而不是盲目去使用

from ultralytics import YOLOMM

if __name__ == "__main__":
    model = YOLOMM('best.pt')
    model.val(
        data='obb.yaml',
        split='val',
        device='0',
        # modality='x',  # 模态消融参数，非必要不要开启
        project='ResTest',
        name='Val_OBB_MM',
    )
