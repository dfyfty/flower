# label_map.py
# 定义英文类别与中文名称映射，以及统一的类别顺序

EN2ZH_LABEL = {
    "daisy": "雏菊",
    "dandelion": "蒲公英",
    "roses": "玫瑰",
    "sunflowers": "向日葵",
    "tulips": "郁金香",
}

# 模型训练与预测时使用的统一类别顺序
CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]

