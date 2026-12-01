"""
pipeline_prefect.py : orchestration du pipeline ML (Churn) avec Prefect.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

import model_pipeline as mp

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"
REPO_URL = "https://github.com/rayansayari/ml-churn-prefect.git"
REPO_DIR = "repo_clone"

# Seuls nos fichiers sont analysés (sinon venv/ est scanné : très lent)
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def _run(cmd) -> None:
    subprocess.run(cmd, check=True)


# ---------------- Tasks données / modèle ----------------
@task(name="git-clone")
def git_clone() -> None:
    """Récupère le projet depuis le repo distant (clone ou pull)."""
    if Path(REPO_DIR).exists():
        _run(["git", "-C", REPO_DIR, "pull", "--ff-only"])
    else:
        _run(["git", "clone", REPO_URL, REPO_DIR])
    get_run_logger().info("Project fetched from remote repository.")


@task(name="install-dependencies")
def install_dependencies() -> None:
    """Installe les dépendances de requirements.txt."""
    _run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    get_run_logger().info("Dependencies installed.")


@task(name="prepare-data")
def prepare_data_task(data_path: str = DATA_PATH):
    """Charge et prétraite les données."""
    result = mp.prepare_data(data_path)
    get_run_logger().info("Data preparation complete.")
    return result


@task(name="train-model")
def train_model_task(x_train, y_train):
    """Entraîne le modèle."""
    model = mp.train_model(x_train, y_train)
    get_run_logger().info("Training complete.")
    return model


@task(name="save-model")
def save_model_task(model, model_path: str = MODEL_PATH) -> None:
    """Sauvegarde le modèle."""
    mp.save_model(model, model_path)
    get_run_logger().info(f"Model saved to {model_path}.")


@task(name="load-model")
def load_model_task(model_path: str = MODEL_PATH):
    """Charge le modèle sauvegardé."""
    model = mp.load_model(model_path)
    get_run_logger().info(f"Model loaded from {model_path}.")
    return model


@task(name="evaluate-model")
def evaluate_model_task(model, x_test, y_test) -> None:
    """Évalue le modèle."""
    mp.evaluate_model(model, x_test, y_test)
    get_run_logger().info("Evaluation complete.")


# ---------------- Tasks suivi du code (étape 4) ----------------
@task(name="format-code")
def format_code() -> None:
    """Formatage avec black."""
    _run([sys.executable, "-m", "black", *CODE_FILES])


@task(name="quality-code")
def quality_code() -> None:
    """Qualité avec flake8."""
    _run([sys.executable, "-m", "flake8", *CODE_FILES])


@task(name="security-code")
def security_code() -> None:
    """Sécurité avec bandit (uniquement sévérité moyenne et plus)."""
    _run([sys.executable, "-m", "bandit", "-ll", *CODE_FILES])


@task(name="unit-tests")
def unit_tests() -> None:
    """Exécute les tests unitaires."""
    _run([sys.executable, "-m", "pytest", "tests/", "-v"])


# ---------------- Task API (atelier 4) ----------------
@task(name="start-api")
def start_api() -> None:
    """Lance l'API FastAPI avec uvicorn (reste actif jusqu'à Ctrl+C)."""
    get_run_logger().info("API disponible sur http://127.0.0.1:8000/docs")
    _run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ]
    )


# ---------------- Flows ----------------
@flow(name="install", log_prints=True)
def flow_install() -> None:
    install_dependencies()


@flow(name="code", log_prints=True)
def flow_code() -> None:
    format_code()
    quality_code()
    security_code()
    unit_tests()


@flow(name="train", log_prints=True)
def flow_train() -> None:
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)


@flow(name="evaluate", log_prints=True)
def flow_evaluate() -> None:
    _, x_test, _, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, x_test, y_test)


@flow(name="all", log_prints=True)
def flow_all() -> None:
    git_clone()  # première étape : récupération du projet
    flow_code()  # étapes code avant la préparation des données
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test)


@flow(name="api", log_prints=True)
def flow_api() -> None:
    start_api()


FLOWS = {
    "install": flow_install,
    "api": flow_api,
    "code": flow_code,
    "train": flow_train,
    "entrainement": flow_train,  # alias, comme dans le sujet
    "evaluate": flow_evaluate,
    "all": flow_all,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
