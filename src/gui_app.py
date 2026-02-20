import sys
import os
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk
import tensorflow as tf

import ttkbootstrap as ttk
from ttkbootstrap.constants import *

from label_map import CLASS_NAMES, EN2ZH_LABEL
from train import IMG_SIZE, MODEL_PATH


class FlowerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("基于机器学习的花卉识别系统")
        self.root.geometry("800x500")  # 窗口大小

        # 当前图片信息
        self.current_image = None
        self.current_image_tk = None
        self.current_path = None

        # 加载模型
        try:
            self.model = self.load_model()
        except Exception as e:
            messagebox.showerror("错误", f"加载模型失败：{e}")
            self.root.destroy()
            return

        # 搭建界面
        self.build_ui()

    def load_model(self):
        model_path = Path(__file__).resolve().parent.joinpath(MODEL_PATH)
        if not model_path.exists():
            raise FileNotFoundError(
                f"未找到模型文件：{model_path}\n请先运行 train.py 进行训练。"
            )
        model = tf.keras.models.load_model(model_path)
        return model

    def build_ui(self):
        # 顶部标题
        title_label = ttk.Label(
            self.root,
            text="基于机器学习的花卉识别系统",
            font=("Microsoft YaHei", 20, "bold"),
        )
        title_label.pack(pady=10)

        # 主框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=BOTH, expand=True, padx=10, pady=10)

        # 左侧：图片预览
        left_frame = ttk.Labelframe(main_frame, text="图片预览")
        left_frame.pack(side=LEFT, fill=BOTH, expand=True, padx=(0, 5))

        self.canvas = tk.Canvas(left_frame, bg="white")
        self.canvas.pack(fill=BOTH, expand=True, padx=5, pady=5)

        # 右侧：操作与结果
        right_frame = ttk.Labelframe(main_frame, text="识别结果")
        right_frame.pack(side=RIGHT, fill=Y, padx=(5, 0))

        # 按钮：选择图片
        btn_select = ttk.Button(
            right_frame,
            text="选择图片",
            command=self.select_image,
            bootstyle=PRIMARY,
        )
        btn_select.pack(pady=10, padx=10, fill=X)

        # 按钮：开始识别
        btn_predict = ttk.Button(
            right_frame,
            text="开始识别",
            command=self.predict_current_image,
            bootstyle=SUCCESS,
        )
        btn_predict.pack(pady=5, padx=10, fill=X)

        # 结果文本
        self.result_label = ttk.Label(
            right_frame,
            text="分类结果：\n尚未识别",
            font=("Microsoft YaHei", 12),
        )
        self.result_label.pack(pady=20, padx=10)

        # 提示说明
        tip_label = ttk.Label(
            right_frame,
            text="支持 JPG / PNG / BMP\n建议上传清晰的花卉图片。",
            font=("Microsoft YaHei", 9),
            foreground="gray",
        )
        tip_label.pack(side=BOTTOM, pady=10, padx=10)

    def select_image(self):
        filetypes = [
            ("图片文件", "*.jpg *.jpeg *.png *.bmp"),
            ("所有文件", "*.*"),
        ]
        filename = filedialog.askopenfilename(
            title="选择花卉图片",
            initialdir=".",
            filetypes=filetypes,
        )
        if not filename:
            return

        self.current_path = Path(filename)
        try:
            image = Image.open(self.current_path).convert("RGB")
        except Exception as e:
            messagebox.showerror("错误", f"无法打开图片：{e}")
            return

        self.current_image = image
        self.show_image_on_canvas(image)
        self.result_label.config(text="分类结果：\n尚未识别")  # 重置结果

    def show_image_on_canvas(self, image: Image.Image):
        """
        将图片按比例缩放后显示在画布中。
        """
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        if canvas_width <= 1 or canvas_height <= 1:
            # 首次布局时，画布尺寸可能还未计算出来
            canvas_width = 400
            canvas_height = 300

        img_w, img_h = image.size
        scale = min(canvas_width / img_w, canvas_height / img_h)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)
        resized = image.resize((new_w, new_h), Image.LANCZOS)

        self.current_image_tk = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(
            canvas_width // 2,
            canvas_height // 2,
            image=self.current_image_tk,
        )

    def preprocess_image(self, image: Image.Image):
        img = image.resize(IMG_SIZE)
        img_array = np.array(img).astype("float32")
        img_array = np.expand_dims(img_array, axis=0)
        return img_array

    def predict_current_image(self):
        if self.current_image is None:
            messagebox.showwarning("提示", "请先选择一张图片。")
            return

        try:
            img_array = self.preprocess_image(self.current_image)
            preds = self.model.predict(img_array)
            prob = float(np.max(preds))
            idx = int(np.argmax(preds))
            en_label = CLASS_NAMES[idx]
            zh_label = EN2ZH_LABEL.get(en_label, en_label)

            text = f"分类结果：\n{zh_label} ({en_label})\n置信度：{prob:.2%}"
            self.result_label.config(text=text)
        except Exception as e:
            messagebox.showerror("错误", f"识别失败：{e}")


def main():
    app_style = ttk.Style(theme="cosmo")  # 现代主题
    root = app_style.master
    FlowerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

