# -*- coding: utf-8 -*-
"""
Clasificador de marcas de carros con una CNN normal entrenada desde cero.

Este archivo sirve para comparar contra tensorflow8_mobilenet.py, que usa
transferencia de aprendizaje con MobileNetV2.

Salida principal: `resultados_carros/cnn_normal/runs/<RUN_ID>/`.

Ejecutar en Windows:
    py -3.12 tensorflow8.py

Ejecutar en WSL:
    source .venv/bin/activate
    python3 tensorflow8.py
"""

import os
import csv
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "Car Brand Classification Dataset"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

RESULTS_ROOT_DIR = BASE_DIR / "resultados_carros"
EXPERIMENT_NAME = "cnn_normal"
EXPERIMENT_FOLDERS = {
    "cnn_normal",
    "mobilenetv2",
    "efficientnetb0",
    "efficientnetv2b0",
    "ensemble_modelos",
    "comparacion_modelos",
}
EXPERIMENT_DIR = RESULTS_ROOT_DIR / EXPERIMENT_NAME
RUN_ID = os.environ.get("RUN_ID") or datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = EXPERIMENT_DIR / "runs" / RUN_ID
LATEST_OUTPUT_DIR = EXPERIMENT_DIR / "latest"
DATA_OUTPUT_DIR = OUTPUT_DIR / "datos"
LOG_OUTPUT_DIR = OUTPUT_DIR / "logs"
MODEL_OUTPUT_DIR = OUTPUT_DIR / "modelos"
PLOT_OUTPUT_DIR = OUTPUT_DIR / "graficas"
METADATA_OUTPUT_DIR = OUTPUT_DIR / "metadata"
RUN_SUMMARY_FILE = EXPERIMENT_DIR / "runs_summary.csv"

IMG_SIZE = 128
CHANNELS = 3
LR = 3e-4
EPOCHS = 50
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 8
MODEL_NAME = "car-brand-cnn-normal"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 123
AUTOTUNE = tf.data.AUTOTUNE
SHOW_PLOTS = os.environ.get("SHOW_PLOTS", "0") == "1"
AUTO_SYNC_WINDOWS = os.environ.get("AUTO_SYNC_WINDOWS", "1") == "1"
WINDOWS_PROJECT_DIR = Path(
    os.environ.get(
        "WINDOWS_PROJECT_DIR",
        "/mnt/c/Users/jcbla/Desktop/ESPE/Sexto Semestre/Aplicaciones/Actividad 22_06",
    )
)


def create_output_dirs():
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    for folder in [
        DATA_OUTPUT_DIR,
        LOG_OUTPUT_DIR,
        MODEL_OUTPUT_DIR,
        PLOT_OUTPUT_DIR,
        METADATA_OUTPUT_DIR,
    ]:
        folder.mkdir(parents=True, exist_ok=True)


def is_running_on_wsl():
    proc_version = Path("/proc/version")
    if not proc_version.exists():
        return False

    return "microsoft" in proc_version.read_text(encoding="utf-8").lower()


def sync_results_to_windows():
    if not AUTO_SYNC_WINDOWS or not is_running_on_wsl():
        return

    if not WINDOWS_PROJECT_DIR.exists():
        print(f"No se encontro la carpeta de Windows para sincronizar: {WINDOWS_PROJECT_DIR}")
        return

    destination = WINDOWS_PROJECT_DIR / RESULTS_ROOT_DIR.name
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)

    for experiment_dir in RESULTS_ROOT_DIR.iterdir():
        if experiment_dir.is_dir() and experiment_dir.name in EXPERIMENT_FOLDERS:
            shutil.copytree(experiment_dir, destination / experiment_dir.name)

    print(f"Resultados sincronizados a Windows: {destination}")


def update_latest_run():
    if LATEST_OUTPUT_DIR.exists():
        shutil.rmtree(LATEST_OUTPUT_DIR)
    shutil.copytree(OUTPUT_DIR, LATEST_OUTPUT_DIR)
    print(f"Ultima corrida actualizada en: {LATEST_OUTPUT_DIR}")


def append_run_summary(history, test_loss, test_accuracy, test_top_3_accuracy):
    accuracy = history.history["accuracy"]
    val_accuracy = history.history["val_accuracy"]
    top_3_accuracy = history.history["top_3_accuracy"]
    val_top_3_accuracy = history.history["val_top_3_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    best_val_accuracy_index = int(np.argmax(val_accuracy))
    best_val_top_3_accuracy_index = int(np.argmax(val_top_3_accuracy))
    best_val_loss_index = int(np.argmin(val_loss))

    fieldnames = [
        "run_id",
        "model_name",
        "epochs_completed",
        "best_val_accuracy_epoch",
        "best_val_accuracy",
        "best_val_top_3_accuracy_epoch",
        "best_val_top_3_accuracy",
        "best_val_loss_epoch",
        "best_val_loss",
        "final_accuracy",
        "final_val_accuracy",
        "final_top_3_accuracy",
        "final_val_top_3_accuracy",
        "final_loss",
        "final_val_loss",
        "test_accuracy",
        "test_top_3_accuracy",
        "test_loss",
        "run_dir",
    ]
    row = {
        "run_id": RUN_ID,
        "model_name": MODEL_NAME,
        "epochs_completed": len(accuracy),
        "best_val_accuracy_epoch": best_val_accuracy_index + 1,
        "best_val_accuracy": f"{val_accuracy[best_val_accuracy_index]:.6f}",
        "best_val_top_3_accuracy_epoch": best_val_top_3_accuracy_index + 1,
        "best_val_top_3_accuracy": f"{val_top_3_accuracy[best_val_top_3_accuracy_index]:.6f}",
        "best_val_loss_epoch": best_val_loss_index + 1,
        "best_val_loss": f"{val_loss[best_val_loss_index]:.6f}",
        "final_accuracy": f"{accuracy[-1]:.6f}",
        "final_val_accuracy": f"{val_accuracy[-1]:.6f}",
        "final_top_3_accuracy": f"{top_3_accuracy[-1]:.6f}",
        "final_val_top_3_accuracy": f"{val_top_3_accuracy[-1]:.6f}",
        "final_loss": f"{loss[-1]:.6f}",
        "final_val_loss": f"{val_loss[-1]:.6f}",
        "test_accuracy": f"{test_accuracy:.6f}",
        "test_top_3_accuracy": f"{test_top_3_accuracy:.6f}",
        "test_loss": f"{test_loss:.6f}",
        "run_dir": OUTPUT_DIR,
    }

    file_exists = RUN_SUMMARY_FILE.exists()
    if file_exists:
        current_header = RUN_SUMMARY_FILE.read_text(encoding="utf-8").splitlines()[0]
        expected_header = ",".join(fieldnames)
        if current_header != expected_header:
            legacy_file = RUN_SUMMARY_FILE.with_name(
                f"{RUN_SUMMARY_FILE.stem}_legacy_{RUN_ID}.csv"
            )
            shutil.move(RUN_SUMMARY_FILE, legacy_file)
            print(f"Resumen anterior movido a: {legacy_file}")
            file_exists = False

    with open(RUN_SUMMARY_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    print(f"Resumen de corridas actualizado en: {RUN_SUMMARY_FILE}")


def show_tensorflow_devices():
    print(f"TensorFlow: {tf.__version__}")

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass
        print(f"GPU detectada: {gpus}")
        print("El entrenamiento usara la grafica.")
    else:
        print("GPU detectada por TensorFlow: ninguna")
        print("El entrenamiento se ejecutara en CPU.")


def count_images(image_dir):
    total = 0
    for path in image_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            total += 1
    return total


def write_dataset_info(class_names):
    train_count = count_images(TRAIN_DIR)
    val_count = count_images(VAL_DIR)
    test_count = count_images(TEST_DIR)
    total_count = train_count + val_count + test_count

    info_file = DATA_OUTPUT_DIR / "dataset_info.txt"
    with open(info_file, "w", encoding="utf-8") as file:
        file.write("Dataset de marcas de carros\n")
        file.write(f"Experimento: {EXPERIMENT_NAME}\n")
        file.write(f"Corrida: {RUN_ID}\n")
        file.write(f"Modelo: CNN normal entrenada desde cero\n")
        file.write(f"Ruta del dataset: {DATASET_DIR}\n")
        file.write(f"Tamano de imagen usado: {IMG_SIZE}x{IMG_SIZE}\n")
        file.write(f"Batch size: {BATCH_SIZE}\n")
        file.write(f"Marcas: {len(class_names)}\n")
        file.write(f"Imagenes train: {train_count}\n")
        file.write(f"Imagenes val: {val_count}\n")
        file.write(f"Imagenes test: {test_count}\n")
        file.write(f"Imagenes totales: {total_count}\n\n")
        file.write("Clases:\n")
        for index, class_name in enumerate(class_names):
            file.write(f"{index}: {class_name}\n")

    print(f"Resumen del dataset guardado en: {info_file}")


def create_datasets():
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
        seed=SEED,
    )
    class_names = train_dataset.class_names

    val_dataset = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",
        class_names=class_names,
        shuffle=False,
    )
    test_dataset = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="int",
        class_names=class_names,
        shuffle=False,
    )

    train_dataset = train_dataset.prefetch(AUTOTUNE)
    val_dataset = val_dataset.prefetch(AUTOTUNE)
    test_dataset = test_dataset.prefetch(AUTOTUNE)

    return train_dataset, val_dataset, test_dataset, class_names


def build_model(num_classes):
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.03),
            tf.keras.layers.RandomZoom(0.08),
            tf.keras.layers.RandomContrast(0.08),
        ],
        name="data_augmentation",
    )

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, CHANNELS), name="input"),
            data_augmentation,
            tf.keras.layers.Rescaling(1.0 / 255),
            tf.keras.layers.Conv2D(32, 5, activation="relu"),
            tf.keras.layers.MaxPooling2D(2),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(64, 5, activation="relu"),
            tf.keras.layers.MaxPooling2D(2),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(128, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(2),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(256, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(2),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(512, activation="relu"),
            tf.keras.layers.Dropout(0.30),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.SparseTopKCategoricalAccuracy(
                k=3, name="top_3_accuracy"
            ),
        ],
    )
    return model


class EpochSummary(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        train_acc = logs.get("accuracy", 0.0)
        val_acc = logs.get("val_accuracy", 0.0)
        train_top_3 = logs.get("top_3_accuracy", 0.0)
        val_top_3 = logs.get("val_top_3_accuracy", 0.0)
        train_loss = logs.get("loss", 0.0)
        val_loss = logs.get("val_loss", 0.0)

        print(
            f"Epoca {epoch + 1:02d}/{EPOCHS} | "
            f"acc: {train_acc:.4f} | val_acc: {val_acc:.4f} | "
            f"top3: {train_top_3:.4f} | val_top3: {val_top_3:.4f} | "
            f"loss: {train_loss:.4f} | val_loss: {val_loss:.4f}"
        )


def plot_training_history(history):
    accuracy = history.history["accuracy"]
    val_accuracy = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs_range = range(1, len(accuracy) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs_range, accuracy, marker="o", label="Entrenamiento")
    ax1.plot(epochs_range, val_accuracy, marker="o", label="Validacion")
    ax1.set_title("Precision por epoca")
    ax1.set_xlabel("Epoca")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs_range, loss, marker="o", label="Entrenamiento")
    ax2.plot(epochs_range, val_loss, marker="o", label="Validacion")
    ax2.set_title("Perdida por epoca")
    ax2.set_xlabel("Epoca")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    output_file = PLOT_OUTPUT_DIR / "cnn_training_history.png"
    plt.savefig(output_file, dpi=150)
    print(f"Grafica de epocas guardada en: {output_file}")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)


def show_predictions(model, test_dataset, class_names):
    sample_dataset = test_dataset.unbatch().shuffle(1000, seed=SEED).take(16).batch(16)
    images, labels = next(iter(sample_dataset))
    model_out = model.predict(images, verbose=0)
    total_images = min(16, len(images))

    fig = plt.figure(figsize=(16, 12))
    for num in range(total_images):
        subplot = fig.add_subplot(4, 4, num + 1)
        predicted_label = class_names[int(np.argmax(model_out[num]))]
        real_label = class_names[int(labels[num])]

        subplot.imshow(images[num].numpy().astype("uint8"))
        plt.title(f"Pred: {predicted_label}\nReal: {real_label}", fontsize=9)
        subplot.axes.get_xaxis().set_visible(False)
        subplot.axes.get_yaxis().set_visible(False)

    plt.tight_layout()
    output_file = PLOT_OUTPUT_DIR / "cnn_predictions.png"
    plt.savefig(output_file, dpi=150)
    print(f"Grafica de predicciones guardada en: {output_file}")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)


def save_confusion_matrix(model, test_dataset, class_names):
    y_true = []
    y_pred = []

    for images, labels in test_dataset:
        predictions = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().astype(int).tolist())
        y_pred.extend(np.argmax(predictions, axis=1).astype(int).tolist())

    num_classes = len(class_names)
    matrix = tf.math.confusion_matrix(
        y_true, y_pred, num_classes=num_classes
    ).numpy()

    csv_file = DATA_OUTPUT_DIR / "cnn_confusion_matrix.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["real/pred"] + class_names)
        for class_name, row in zip(class_names, matrix):
            writer.writerow([class_name] + row.astype(int).tolist())

    normalized = matrix.astype(np.float32)
    row_sums = normalized.sum(axis=1, keepdims=True)
    normalized = np.divide(
        normalized,
        row_sums,
        out=np.zeros_like(normalized),
        where=row_sums != 0,
    )

    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(normalized, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Matriz de confusion normalizada - CNN")
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Real")
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    plt.tight_layout()

    plot_file = PLOT_OUTPUT_DIR / "cnn_confusion_matrix.png"
    plt.savefig(plot_file, dpi=180)
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)

    print(f"Matriz de confusion guardada en: {csv_file}")
    print(f"Grafica de matriz de confusion guardada en: {plot_file}")


def main():
    create_output_dirs()
    show_tensorflow_devices()

    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"No existe la carpeta de entrenamiento: {TRAIN_DIR}")
    if not VAL_DIR.exists():
        raise FileNotFoundError(f"No existe la carpeta de validacion: {VAL_DIR}")
    if not TEST_DIR.exists():
        raise FileNotFoundError(f"No existe la carpeta de prueba: {TEST_DIR}")

    train_dataset, val_dataset, test_dataset, class_names = create_datasets()

    print(f"Marcas detectadas ({len(class_names)}): {', '.join(class_names)}")
    with open(METADATA_OUTPUT_DIR / "car_brand_classes.txt", "w", encoding="utf-8") as file:
        file.write("\n".join(class_names))
    write_dataset_info(class_names)

    print("\nConfiguracion del entrenamiento")
    print(f"Corrida: {RUN_ID}")
    print("Modelo: CNN normal entrenada desde cero")
    print("Capas convolucionales: 4")
    print(f"Imagenes de entrenamiento: {count_images(TRAIN_DIR)}")
    print(f"Imagenes de validacion: {count_images(VAL_DIR)}")
    print(f"Imagenes de prueba: {count_images(TEST_DIR)}")
    print(f"Tamano de imagen: {IMG_SIZE}x{IMG_SIZE}")
    print(f"Canales: {CHANNELS} (RGB)")
    print(f"Epocas maximas: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LR}")

    model = build_model(num_classes=len(class_names))
    model.summary()

    callbacks = [
        EpochSummary(),
        tf.keras.callbacks.CSVLogger(LOG_OUTPUT_DIR / "cnn_training_log.csv"),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_OUTPUT_DIR / f"{MODEL_NAME}-best.keras",
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_dataset,
        epochs=EPOCHS,
        validation_data=val_dataset,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_accuracy, test_top_3_accuracy = model.evaluate(
        test_dataset, verbose=1
    )
    print(
        f"Exactitud en test: {test_accuracy:.4f} | "
        f"Top-3 test: {test_top_3_accuracy:.4f} | "
        f"Perdida: {test_loss:.4f}"
    )

    model.save(MODEL_OUTPUT_DIR / f"{MODEL_NAME}.keras")
    print(f"\nResultados guardados en: {OUTPUT_DIR}")
    plot_training_history(history)
    show_predictions(model, test_dataset, class_names)
    save_confusion_matrix(model, test_dataset, class_names)
    append_run_summary(history, test_loss, test_accuracy, test_top_3_accuracy)
    update_latest_run()
    sync_results_to_windows()


if __name__ == "__main__":
    if "EPOCHS" in os.environ:
        EPOCHS = int(os.environ["EPOCHS"])
    if "BATCH_SIZE" in os.environ:
        BATCH_SIZE = int(os.environ["BATCH_SIZE"])

    main()
