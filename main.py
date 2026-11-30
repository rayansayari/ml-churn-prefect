"""
main.py : exécute les étapes du pipeline via des arguments CLI.
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    predict_customer,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn")
    parser.add_argument("--data", default=DATA_PATH, help="chemin du CSV")
    parser.add_argument("--model", default=MODEL_PATH, help="chemin du modèle")
    parser.add_argument("--train", action="store_true", help="entraîner et sauvegarder")
    parser.add_argument(
        "--evaluate", action="store_true", help="évaluer le modèle sauvegardé"
    )
    parser.add_argument(
        "--predict", action="store_true", help="prédire un client exemple"
    )
    parser.add_argument("--all", action="store_true", help="train + evaluate")
    args = parser.parse_args()

    if not (args.train or args.evaluate or args.predict or args.all):
        parser.print_help()
        return

    if args.train or args.all:
        print("== Préparation des données ==")
        x_train, x_test, y_train, y_test = prepare_data(args.data)
        print("== Entraînement ==")
        model = train_model(x_train, y_train)
        save_model(model, args.model)
        if args.all:
            print("== Évaluation ==")
            evaluate_model(model, x_test, y_test)

    if args.evaluate and not args.all:
        _, x_test, _, y_test = prepare_data(args.data)
        model = load_model(args.model)
        evaluate_model(model, x_test, y_test)

    if args.predict:
        model = load_model(args.model)
        customer = [850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]
        print("Prédiction (1 = churn, 0 = reste) :", predict_customer(model, customer))


if __name__ == "__main__":
    main()
