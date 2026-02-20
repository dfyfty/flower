# 基于机器学习的花卉识别系统

这是一个使用 TensorFlow/Keras 实现的花卉识别系统工程项目，包含：

- 自定义 CNN 模型训练脚本
- 模型评估脚本
- 命令行预测脚本
- 可视化桌面 GUI 应用（Tkinter + ttkbootstrap）

## 目录结构

```text
flower_project/
├─ data/
│  └─ flower_photos/        # 数据集根目录（需自行准备）
│      ├─ daisy/
│      ├─ dandelion/
│      ├─ roses/
│      ├─ sunflowers/
│      └─ tulips/
├─ docs/
│  └─ EIEU24060陈琼莲开题报告.doc  # 开题报告（如已复制）
├─ models/
│  └─ flower_model.h5       # 训练后自动生成
├─ src/
│  ├─ train.py              # 训练脚本（含“先检查后训练”）
│  ├─ evaluate.py           # 评估脚本
│  ├─ predict.py            # 命令行预测
│  └─ gui_app.py            # GUI 主程序
├─ label_map.py             # 标签映射（中英文）
└─ requirements.txt         # 依赖列表
```

## 使用步骤

1. 安装依赖：

   ```bash
   pip install -r requirements.txt
   ```

2. 准备数据集：

   在 `data/flower_photos/` 下创建 5 个子文件夹：

   ```text
   daisy/
   dandelion/
   roses/
   sunflowers/
   tulips/
   ```

   并分别放入对应类别的图片。

3. 训练模型：

   ```bash
   cd src
   python train.py
   ```

   - 若 `../models/flower_model.h5` 已存在，脚本会提示并终止，避免重复训练。
   - 若不存在，将加载数据集、构建 CNN 模型并训练，训练完成后保存模型。

4. 模型评估：

   ```bash
   cd src
   python evaluate.py
   ```

5. 命令行预测：

   ```bash
   cd src
   python predict.py ../test_images/your_flower.jpg
   ```

6. 启动 GUI 应用：

   ```bash
   cd src
   python gui_app.py
   ```

   在弹出的窗口中选择图片，即可看到中文花卉名称和置信度。

