import sys
import os
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from label_map import CLASS_NAMES

print("可见 GPU：", tf.config.list_physical_devices("GPU"))


# 全局配置
IMG_SIZE = (180, 180)
BATCH_SIZE = 32
EPOCHS = 30
# 相对 train.py 的路径
DATA_DIR = "../data/flower_photos"
MODEL_PATH = "../models/flower_model.h5"


def load_datasets():
    """
    从目录加载数据集，并进行训练集/验证集划分与预处理、缓存和预取。
    目录结构示例：
        data/flower_photos/
            daisy/
            dandelion/
            roses/
            sunflowers/
            tulips/
    """
    data_dir = Path(__file__).resolve().parent.joinpath(DATA_DIR)

    # 数据增强层（只在训练集上应用）
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ]
    )

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",  # one-hot 编码
        class_names=CLASS_NAMES,   # 固定类别顺序
    )

    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        class_names=CLASS_NAMES,
    )

    # 在训练集上应用数据增强
    train_ds = train_ds.map(
        lambda x, y: (data_augmentation(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)

    return train_ds, val_ds


def build_cnn_model(input_shape=(180, 180, 3), num_classes=5):
    """
    带有批归一化和较大全连接层的 CNN 模型，
    搭配上方的数据增强，通常可以获得更好的准确率。
    """
    model = models.Sequential(
        [
            layers.Rescaling(1.0 / 255, input_shape=input_shape),

            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),

            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),

            layers.Conv2D(128, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),

            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train():
    """
    训练主流程：
    - 若模型已存在，直接提示并退出（避免重复训练）；
    - 否则加载数据、构建模型并开始训练。
    """
    model_path = Path(__file__).resolve().parent.joinpath(MODEL_PATH)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    if model_path.exists():
        print(f"[INFO] 已检测到已训练模型: {model_path}")
        print("[INFO] 如需重新训练，可先删除该文件再运行 train.py")
        return

    print("[INFO] 加载数据集...")
    train_ds, val_ds = load_datasets()

    print("[INFO] 构建模型...")
    model = build_cnn_model(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        num_classes=len(CLASS_NAMES),
    )

    # 回调：保存最优权重、早停
    checkpoint_cb = keras.callbacks.ModelCheckpoint(
        filepath=str(model_path),
        monitor="val_accuracy",
        save_best_only=True,
        save_weights_only=False,
        verbose=1,
    )

    earlystop_cb = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    print("[INFO] 开始训练...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[checkpoint_cb, earlystop_cb],
    )

    print("[INFO] 训练完成，模型已保存在:", model_path)


if __name__ == "__main__":
    train()

