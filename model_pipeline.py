"""
model_pipeline.py
Pipeline ML modulaire pour la prédiction du churn (Churn_Modelling.csv).
"""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

TARGET = "Exited"
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]
GENDER_MAP = {"Female": 0, "Male": 1}


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """Charge et prétraite les données.

    Returns:
        tuple: (x_train, x_test, y_train, y_test)
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")
    if not 0 < test_size < 1:
        raise ValueError("test_size doit être compris entre 0 et 1 (exclus).")

    df = pd.read_csv(csv_path)
    if TARGET not in df.columns:
        raise ValueError(f"Colonne cible '{TARGET}' absente du fichier.")

    df = df.drop_duplicates()
    df["Gender"] = df["Gender"].map(GENDER_MAP)
    df = df.drop(columns=COLUMNS_TO_DROP, errors="ignore")
    df = df.dropna()

    x = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier et le retourne."""
    if len(x_train) != len(y_train):
        raise ValueError("x_train et y_train n'ont pas la même taille.")
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle : accuracy, matrice de confusion, rapport.

    Returns:
        dict: {"accuracy", "confusion_matrix", "report"}
    """
    y_pred = model.predict(x_test)
    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred),
    }
    print(f"Accuracy : {results['accuracy'] * 100:.2f} %")
    print("Matrice de confusion :")
    print(results["confusion_matrix"])
    print(results["report"])
    return results


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Modèle introuvable : {path}. Lancez d'abord --train.")
    return joblib.load(path)


def predict_customer(model, customer):
    """Prédit le churn d'un client (1 = part, 0 = reste).

    customer : [CreditScore, Gender, Age, Tenure, Balance,
                NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary]
    """
    columns = [
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    ]
    if len(customer) != len(columns):
        raise ValueError(f"Il faut {len(columns)} valeurs : {columns}")
    return int(model.predict(pd.DataFrame([customer], columns=columns))[0])
