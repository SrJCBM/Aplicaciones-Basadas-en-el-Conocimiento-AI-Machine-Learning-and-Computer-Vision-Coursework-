# -*- coding: utf-8 -*-
"""
Evalua un ensemble de modelos ya entrenados.

Usa validacion para elegir pesos y despues evalua una sola vez en test.
No entrena modelos nuevos.

Variables utiles: MAX_ENSEMBLE_MODELS, ENSEMBLE_GRID_STEPS,
ENSEMBLE_BATCH_SIZE y ENSEMBLE_TTA_FLIP.
"""

import csv
import os
import shutil
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "Car Brand Classification Dataset"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"
RESULTS_ROOT_DIR = BASE_DIR / "resultados_carros"
OUTPUT_DIR = RESULTS_ROOT_DIR / "ensemble_modelos"
DATA_OUTPUT_DIR = OUTPUT_DIR / "datos"
PLOT_OUTPUT_DIR = OUTPUT_DIR / "graficas"

SYNC_FOLDERS = {
    "cnn_normal",
    "mobilenetv2",
    "efficientnetb0",
    "efficientnetv2b0",
    "ensemble_modelos",
    "comparacion_modelos",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_MODELS = int(os.environ.get("MAX_ENSEMBLE_MODELS", "6"))
GRID_STEPS = int(os.environ.get("ENSEMBLE_GRID_STEPS", "10"))
BATCH_SIZE = int(os.environ.get("ENSEMBLE_BATCH_SIZE", "32"))
USE_TTA_FLIP = os.environ.get("ENSEMBLE_TTA_FLIP", "0") == "1"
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


def read_summary_rows(experiment_name):
    summary_file = RESULTS_ROOT_DIR / experiment_name / "runs_summary.csv"
    if not summary_file.exists():
        return []

    with open(summary_file, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def discover_candidates():
    candidates = []
    specs = [
        ("mobilenetv2", "car-brand-mobilenetv2-best.keras"),
        ("efficientnetb0", "car-brand-efficientnetb0-best.keras"),
        ("efficientnetv2b0", "car-brand-efficientnetv2b0-best.keras"),
    ]

    for experiment_name, model_file_name in specs:
        for row in read_summary_rows(experiment_name):
            run_id = row["run_id"]
            model_path = (
                RESULTS_ROOT_DIR
                / experiment_name
                / "runs"
                / run_id
                / "modelos"
                / model_file_name
            )
            if not model_path.exists():
                continue

            candidates.append(
                {
                    "name": f"{experiment_name}:{run_id}",
                    "experiment": experiment_name,
                    "run_id": run_id,
                    "model_path": model_path,
                    "val_accuracy": float(row.get("best_val_accuracy", "0") or 0),
                    "test_accuracy": float(row.get("test_accuracy", "0") or 0),
                    "test_top_3_accuracy": float(row.get("test_top_3_accuracy", "0") or 0),
                }
            )

    candidates.sort(key=lambda item: item["val_accuracy"], reverse=True)
    return candidates[:MAX_MODELS]


def make_dataset(split_dir, img_size, class_names):
    return tf.keras.utils.image_dataset_from_directory(
        split_dir,
        image_size=(img_size, img_size),
        batch_size=BATCH_SIZE,
        label_mode="int",
        class_names=class_names,
        shuffle=False,
    )


def predict_for_model(model, split_dir, class_names):
    img_size = int(model.input_shape[1])
    dataset = make_dataset(split_dir, img_size, class_names)
    labels = np.concatenate([labels.numpy() for _, labels in dataset], axis=0)
    probabilities = model.predict(dataset, verbose=1)

    if USE_TTA_FLIP:
        flipped_dataset = dataset.map(
            lambda images, labels: (tf.image.flip_left_right(images), labels),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        flipped_probabilities = model.predict(flipped_dataset, verbose=1)
        probabilities = (probabilities + flipped_probabilities) / 2.0

    return probabilities.astype(np.float32), labels.astype(np.int64)


def accuracy_from_probs(probabilities, labels):
    predictions = np.argmax(probabilities, axis=1)
    return float(np.mean(predictions == labels))


def top_k_accuracy_from_probs(probabilities, labels, k=3):
    top_k = np.argsort(probabilities, axis=1)[:, -k:]
    return float(np.mean([label in row for label, row in zip(labels, top_k)]))


def integer_weight_vectors(num_models, total):
    # Particiones enteras no negativas que suman "total".
    for cuts in combinations(range(total + num_models - 1), num_models - 1):
        previous = -1
        weights = []
        for cut in cuts + (total + num_models - 1,):
            weights.append(cut - previous - 1)
            previous = cut
        if sum(weights) == total:
            yield np.array(weights, dtype=np.float32) / float(total)


def evaluate_weight_grid(val_predictions, val_labels):
    num_models = len(val_predictions)
    stacked = np.stack(val_predictions, axis=0)

    best = {
        "weights": np.ones(num_models, dtype=np.float32) / num_models,
        "val_accuracy": -1.0,
        "val_top_3_accuracy": -1.0,
    }

    for weights in integer_weight_vectors(num_models, GRID_STEPS):
        if np.count_nonzero(weights) == 0:
            continue

        probabilities = np.tensordot(weights, stacked, axes=(0, 0))
        accuracy = accuracy_from_probs(probabilities, val_labels)
        top_3_accuracy = top_k_accuracy_from_probs(probabilities, val_labels, k=3)

        if (accuracy, top_3_accuracy) > (
            best["val_accuracy"],
            best["val_top_3_accuracy"],
        ):
            best = {
                "weights": weights,
                "val_accuracy": accuracy,
                "val_top_3_accuracy": top_3_accuracy,
            }

    return best


def save_confusion_matrix(probabilities, labels, class_names):
    predictions = np.argmax(probabilities, axis=1)
    matrix = tf.math.confusion_matrix(
        labels, predictions, num_classes=len(class_names)
    ).numpy()

    csv_file = DATA_OUTPUT_DIR / "ensemble_confusion_matrix.csv"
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
    ax.set_title("Matriz de confusion normalizada - Ensemble")
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Real")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    plt.tight_layout()
    plot_file = PLOT_OUTPUT_DIR / "ensemble_confusion_matrix.png"
    plt.savefig(plot_file, dpi=180)
    plt.close(fig)

    print(f"Matriz de confusion guardada en: {csv_file}")
    print(f"Grafica de matriz de confusion guardada en: {plot_file}")


def write_outputs(candidates, per_model_metrics, best_weights, val_metrics, test_metrics):
    metrics_file = DATA_OUTPUT_DIR / "ensemble_model_metrics.csv"
    with open(metrics_file, "w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "name",
            "experiment",
            "run_id",
            "weight",
            "val_accuracy",
            "val_top_3_accuracy",
            "test_accuracy",
            "test_top_3_accuracy",
            "model_path",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for candidate, metrics, weight in zip(candidates, per_model_metrics, best_weights):
            writer.writerow(
                {
                    "name": candidate["name"],
                    "experiment": candidate["experiment"],
                    "run_id": candidate["run_id"],
                    "weight": f"{weight:.4f}",
                    "val_accuracy": f"{metrics['val_accuracy']:.6f}",
                    "val_top_3_accuracy": f"{metrics['val_top_3_accuracy']:.6f}",
                    "test_accuracy": f"{metrics['test_accuracy']:.6f}",
                    "test_top_3_accuracy": f"{metrics['test_top_3_accuracy']:.6f}",
                    "model_path": candidate["model_path"],
                }
            )

    summary_file = DATA_OUTPUT_DIR / "ensemble_summary.txt"
    with open(summary_file, "w", encoding="utf-8") as file:
        file.write("Ensemble de modelos\n")
        file.write(f"Modelos usados: {len(candidates)}\n")
        file.write(f"Grid steps: {GRID_STEPS}\n\n")
        file.write(f"TTA horizontal flip: {USE_TTA_FLIP}\n\n")
        file.write("Pesos elegidos por validacion:\n")
        for candidate, weight in zip(candidates, best_weights):
            file.write(f"- {candidate['name']}: {weight:.4f}\n")
        file.write("\nValidacion:\n")
        file.write(f"accuracy: {val_metrics['accuracy']:.6f}\n")
        file.write(f"top_3_accuracy: {val_metrics['top_3_accuracy']:.6f}\n")
        file.write("\nTest:\n")
        file.write(f"accuracy: {test_metrics['accuracy']:.6f}\n")
        file.write(f"top_3_accuracy: {test_metrics['top_3_accuracy']:.6f}\n")

    print(f"Metricas por modelo guardadas en: {metrics_file}")
    print(f"Resumen de ensemble guardado en: {summary_file}")


def main():
    create_output_dirs()
    class_names = get_class_names()
    candidates = discover_candidates()

    if len(candidates) < 2:
        raise RuntimeError("Se necesitan al menos 2 modelos para hacer ensemble.")

    print("Modelos candidatos:")
    for candidate in candidates:
        print(
            f"- {candidate['name']} | val={candidate['val_accuracy']:.4f} | "
            f"test={candidate['test_accuracy']:.4f}"
        )

    val_predictions = []
    test_predictions = []
    val_labels = None
    test_labels = None
    per_model_metrics = []

    for candidate in candidates:
        print(f"\nCargando modelo: {candidate['name']}")
        model = tf.keras.models.load_model(candidate["model_path"])

        current_val_predictions, current_val_labels = predict_for_model(
            model, VAL_DIR, class_names
        )
        current_test_predictions, current_test_labels = predict_for_model(
            model, TEST_DIR, class_names
        )

        if val_labels is None:
            val_labels = current_val_labels
            test_labels = current_test_labels
        elif not np.array_equal(val_labels, current_val_labels) or not np.array_equal(
            test_labels, current_test_labels
        ):
            raise RuntimeError("Las etiquetas no coinciden entre modelos.")

        val_predictions.append(current_val_predictions)
        test_predictions.append(current_test_predictions)

        metrics = {
            "val_accuracy": accuracy_from_probs(current_val_predictions, val_labels),
            "val_top_3_accuracy": top_k_accuracy_from_probs(
                current_val_predictions, val_labels, k=3
            ),
            "test_accuracy": accuracy_from_probs(current_test_predictions, test_labels),
            "test_top_3_accuracy": top_k_accuracy_from_probs(
                current_test_predictions, test_labels, k=3
            ),
        }
        per_model_metrics.append(metrics)
        print(
            f"Val acc: {metrics['val_accuracy']:.4f} | "
            f"Test acc: {metrics['test_accuracy']:.4f} | "
            f"Test top3: {metrics['test_top_3_accuracy']:.4f}"
        )

    print("\nBuscando mejores pesos por validacion...")
    best = evaluate_weight_grid(val_predictions, val_labels)
    weights = best["weights"]

    val_ensemble = np.tensordot(weights, np.stack(val_predictions, axis=0), axes=(0, 0))
    test_ensemble = np.tensordot(weights, np.stack(test_predictions, axis=0), axes=(0, 0))

    val_metrics = {
        "accuracy": accuracy_from_probs(val_ensemble, val_labels),
        "top_3_accuracy": top_k_accuracy_from_probs(val_ensemble, val_labels, k=3),
    }
    test_metrics = {
        "accuracy": accuracy_from_probs(test_ensemble, test_labels),
        "top_3_accuracy": top_k_accuracy_from_probs(test_ensemble, test_labels, k=3),
    }

    print("\nPesos elegidos:")
    for candidate, weight in zip(candidates, weights):
        print(f"- {candidate['name']}: {weight:.4f}")

    print(
        f"\nEnsemble validacion: acc={val_metrics['accuracy']:.4f} | "
        f"top3={val_metrics['top_3_accuracy']:.4f}"
    )
    print(
        f"Ensemble test: acc={test_metrics['accuracy']:.4f} | "
        f"top3={test_metrics['top_3_accuracy']:.4f}"
    )

    save_confusion_matrix(test_ensemble, test_labels, class_names)
    write_outputs(candidates, per_model_metrics, weights, val_metrics, test_metrics)
    sync_results_to_windows()


if __name__ == "__main__":
    main()
