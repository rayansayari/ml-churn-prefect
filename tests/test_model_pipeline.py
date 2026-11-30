from model_pipeline import prepare_data

DATA_PATH = "Churn_Modelling.csv"


def test_prepare_data_shapes():
    """prepare_data renvoie 4 jeux de données cohérents."""
    x_train, x_test, y_train, y_test = prepare_data(DATA_PATH)
    assert len(x_train) == len(y_train)
    assert len(x_test) == len(y_test)
    assert len(x_train) > len(x_test) > 0
