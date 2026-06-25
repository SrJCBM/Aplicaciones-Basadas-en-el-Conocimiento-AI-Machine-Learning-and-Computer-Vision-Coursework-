# -*- coding: utf-8 -*-
"""
Compara predicciones de los modelos entrenados sobre las mismas imagenes.

Entrada: modelos guardados en `resultados_carros/*/latest/modelos` e imagenes
de prueba en `Car Brand Classification Dataset/test`.
Salida: CSV con predicciones por imagen y grafica comparativa.

Ejecutar en WSL:
    source .venv/bin/activate
    python3 comparar_modelos.py
"""

import os
import csv
import random
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "Car Brand Classification Dataset"
TEST_DIR = DATASET_DIR / "test"

RESULTS_ROOT_DIR = BASE_DIR / "resultados_carros"
COMPARISON_DIR = RESULTS_ROOT_DIR / "comparacion_modelos"
DATA_OUTPUT_DIR = COMPARISON_DIR / "datos"
PLOT_OUTPUT_DIR = COMPARISON_DIR / "graficas"
SYNC_FOLDERS = {
    "cnn_normal",
    "mobilenetv2",
    "efficientnetb0",
    "efficientnetv2b0",
    "ensemble_modelos",
    "comparacion_modelos",
}

MODEL_CANDIDATES = [
    {
        "name": "CNN best",
        "paths": [
            RESULTS_ROOT_DIR / "cnn_normal" / "latest" / "modelos" / "car-brand-cnn-normal-best.keras",
            RESULTS_ROOT_DIR / "cnn_normal" / "modelos" / "car-brand-cnn-normal-best.keras",
        ],
    },
    {
        "name": "CNN final",
        "paths": [
            RESULTS_ROOT_DIR / "cnn_normal" / "latest" / "modelos" / "car-brand-cnn-normal.keras",
            RESULTS_ROOT_DIR / "cnn_normal" / "modelos" / "car-brand-cnn-normal.keras",
        ],
    },
    {
        "name": "MobileNet best",
        "paths": [
            RESULTS_ROOT_DIR / "mobilenetv2" / "latest" / "modelos" / "car-brand-mobilenetv2-best.keras",
            RESULTS_ROOT_DIR / "mobilenetv2" / "modelos" / "car-brand-mobilenetv2-best.keras",
        ],
    },
    {
        "name": "MobileNet final",
        "paths": [
            RESULTS_ROOT_DIR / "mobilenetv2" / "latest" / "modelos" / "car-brand-mobilenetv2.keras",
            RESULTS_ROOT_DIR / "mobilenetv2" / "modelos" / "car-brand-mobilenetv2.keras",
        ],
    },
    {
        "name": "EfficientNet best",
        "paths": [
            RESULTS_ROOT_DIR / "efficientnetb0" / "latest" / "modelos" / "car-brand-efficientnetb0-best.keras",
            RESULTS_ROOT_DIR / "efficientnetb0" / "modelos" / "car-brand-efficientnetb0-best.keras",
        ],
    },
    {
        "name": "EfficientNet final",
        "paths": [
            RESULTS_ROOT_DIR / "efficientnetb0" / "latest" / "modelos" / "car-brand-efficientnetb0.keras",
            RESULTS_ROOT_DIR / "efficientnetb0" / "modelos" / "car-brand-efficientnetb0.keras",
        ],
    },
    {
        "name": "EfficientNetV2 best",
        "paths": [
            RESULTS_ROOT_DIR / "efficientnetv2b0" / "latest" / "modelos" / "car-brand-efficientnetv2b0-best.keras",
            RESULTS_ROOT_DIR / "efficientnetv2b0" / "modelos" / "car-brand-efficientnetv2b0-best.keras",
        ],
    },
    {
        "name": "EfficientNetV2 final",
        "paths": [
            RESULTS_ROOT_DIR / "efficientnetv2b0" / "latest" / "modelos" / "car-brand-efficientnetv2b0.keras",
            RESULTS_ROOT_DIR / "efficientnetv2b0" / "modelos" / "car-brand-efficientnetv2b0.keras",
        ],
    },
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 123
SAMPLE_COUNT = int(os.environ.get("SAMPLE_COUNT", "16"))
SHOW_PLOTS = os.environ.get("SHOW_PLOTS", "0") == "1"
AUTO_SYNC_WINDOWS = os.environ.get("AUTO_SYNC_WINDOWS", "1") == "1"
WINDOWS_PROJECT_DIR = Path(
    os.environ.get(
        "WINDOWS_PROJECT_DIR",
        "/mnt/c/Users/jcbla/Desktop/ESPE/Sexto Semestre/Aplicaciones/Actividad 22_06",
    )
)


def create_output_dirs():
    DATA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def is_running_on_wsl():
    proc_version = Path("/proc/version")
    return proc_version.exists() and "microsoft" in proc_version.read_text(encoding="utf-8").lower()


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

    for folder in RESULTS_ROOT_DIR.iterdir():
        if folder.is_dir() and folder.name in SYNC_FOLDERS:
            shutil.copytree(folder, destination / folder.name)

    print(f"Resultados sincronizados a Windows: {destination}")


def get_class_names():
    return sorted(item.name for item in TEST_DIR.iterdir() if item.is_dir())


def get_test_images(class_names):
    image_paths = []
    for class_name in class_names:
        class_dir = TEST_DIR / class_name
        for path in class_dir.iterdir():
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                image_paths.append((path, class_name))

    if not image_paths:
        raise ValueError(f"No se encontraron imagenes en: {TEST_DIR}")

    random.seed(SEED)
    random.shuffle(image_paths)
    return image_paths[: min(SAMPLE_COUNT, len(image_paths))]


def load_available_models():
    models = []
    for candidate in MODEL_CANDIDATES:
        model_path = next((path for path in candidate["paths"] if path.exists()), None)
        if model_path is None:
            print(f"Modelo no encontrado, se omite: {candidate['name']}")
            continue

        model = tf.keras.models.load_model(model_path)
        input_shape = model.input_shape
        img_size = int(input_shape[1])
        models.append(
            {
                "name": candidate["name"],
                "path": model_path,
                "model": model,
                "img_size": img_size,
            }
        )
        print(f"Modelo cargado: {candidate['name']} -> {model_path}")

    if not models:
        raise FileNotFoundError("No hay modelos entrenados para comparar.")

    return models


def predict_image(model_info, image_path, class_names):
    img_size = model_info["img_size"]
    image = tf.keras.utils.load_img(image_path, target_size=(img_size, img_size))
    array = tf.keras.utils.img_to_array(image)
    array = np.expand_dims(array, axis=0)

    probabilities = model_info["model"].predict(array, verbose=0)[0]
    class_index = int(np.argmax(probabilities))
    confidence = float(probabilities[class_index])
    return class_names[class_index], confidence


def collect_predictions(models, sample_images, class_names):
    rows = []
    correct_counts = {model_info["name"]: 0 for model_info in models}

    for image_path, real_label in sample_images:
        predictions = []
        for model_info in models:
            predicted_label, confidence = predict_image(model_info, image_path, class_names)
            is_correct = predicted_label == real_label
            if is_correct:
                correct_counts[model_info["name"]] += 1

            predictions.append(
                {
                    "model": model_info["name"],
                    "predicted_label": predicted_label,
                    "confidence": confidence,
                    "is_correct": is_correct,
                }
            )

        rows.append(
            {
                "image_path": image_path,
                "real_label": real_label,
                "predictions": predictions,
            }
        )

    return rows, correct_counts


def write_comparison_info(models, sample_images, correct_counts):
    info_file = DATA_OUTPUT_DIR / "comparison_info.txt"
    with open(info_file, "w", encoding="utf-8") as file:
        file.write("Comparacion de modelos\n")
        file.write(f"Imagenes comparadas: {len(sample_images)}\n\n")
        file.write("Modelos:\n")
        for model_info in models:
            file.write(f"- {model_info['name']}: {model_info['path']}\n")
        file.write("\nAciertos en la muestra:\n")
        for model_name, correct in correct_counts.items():
            accuracy = correct / len(sample_images)
            file.write(f"- {model_name}: {correct}/{len(sample_images)} ({accuracy:.2%})\n")
        file.write("\nImagenes:\n")
        for path, real_label in sample_images:
            file.write(f"- {real_label}: {path}\n")

    print(f"Resumen de comparacion guardado en: {info_file}")


def write_predictions_csv(rows):
    csv_file = DATA_OUTPUT_DIR / "comparison_predictions.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "image_path",
                "real_label",
                "model",
                "predicted_label",
                "confidence",
                "is_correct",
            ]
        )

        for row in rows:
            for prediction in row["predictions"]:
                writer.writerow(
                    [
                        row["image_path"],
                        row["real_label"],
                        prediction["model"],
                        prediction["predicted_label"],
                        f"{prediction['confidence']:.6f}",
                        prediction["is_correct"],
                    ]
                )

    print(f"CSV de predicciones guardado en: {csv_file}")


def plot_comparison(rows):
    cols = 4
    plot_rows = int(np.ceil(len(rows) / cols))
    fig = plt.figure(figsize=(18, plot_rows * 4.2))

    for index, row in enumerate(rows):
        image_path = row["image_path"]
        real_label = row["real_label"]
        subplot = fig.add_subplot(plot_rows, cols, index + 1)
        original = tf.keras.utils.load_img(image_path, target_size=(224, 224))

        lines = [f"Real: {real_label}"]
        for prediction in row["predictions"]:
            lines.append(
                f"{prediction['model']}: "
                f"{prediction['predicted_label']} ({prediction['confidence']:.1%})"
            )

        subplot.imshow(original)
        subplot.set_title("\n".join(lines), fontsize=8)
        subplot.axes.get_xaxis().set_visible(False)
        subplot.axes.get_yaxis().set_visible(False)

    plt.tight_layout()
    output_file = PLOT_OUTPUT_DIR / "comparacion_predicciones.png"
    plt.savefig(output_file, dpi=150)
    print(f"Grafica de comparacion guardada en: {output_file}")

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)


def main():
    create_output_dirs()

    if not TEST_DIR.exists():
        raise FileNotFoundError(f"No existe la carpeta de prueba: {TEST_DIR}")

    class_names = get_class_names()
    models = load_available_models()
    sample_images = get_test_images(class_names)
    rows, correct_counts = collect_predictions(models, sample_images, class_names)

    write_comparison_info(models, sample_images, correct_counts)
    write_predictions_csv(rows)
    plot_comparison(rows)
    sync_results_to_windows()


if __name__ == "__main__":
    main()
