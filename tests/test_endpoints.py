# shared fixtures: pytest loads this file automatically
import importlib
import sys
from unittest.mock import MagicMock

import dotenv
import mlflow.lightgbm
import pytest
from fastapi.testclient import TestClient
from sample_data import VALID
from serving.validation import LightGbmInput

APP_MODULE = "serving.main"

@pytest.fixture
def load_app(monkeypatch):
    # returns a function that imports the app fresh, with no .env and no MLflow server
    def _load(loader, version=None):
        monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False) #monkeypatch change real ojects with custom ones
        monkeypatch.delenv("MLFLOW_MODEL_ALIAS", raising=False)
        monkeypatch.delenv("MLFLOW_MODEL_VERSION", raising=False)
        if version:
            monkeypatch.setenv("MLFLOW_MODEL_VERSION", version)
        monkeypatch.setattr(mlflow.lightgbm, "load_model", loader)
        sys.modules.pop(APP_MODULE, None)
        module = importlib.import_module(APP_MODULE)
        monkeypatch.setattr(module, "CATEGORICAL_COLS", ["dep_part_of_day"])
        return module

    return _load


@pytest.fixture
def model():
    fake = MagicMock()
    fake.feature_name.return_value = list(VALID)
    fake.predict.return_value = [0.8]
    return fake


@pytest.fixture
def app_ok(load_app, model):
    return load_app(MagicMock(return_value=model))


@pytest.fixture
def app_broken(load_app):
    return load_app(MagicMock(side_effect=RuntimeError("down")))


@pytest.fixture
def client(app_ok):
    return TestClient(app_ok.app)


@pytest.fixture
def broken_client(app_broken):
    return TestClient(app_broken.app)


def test_root_redirects(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/welcome"


def test_welcome_with_model(client):
    body = client.get("/welcome").json()
    assert body["ok"] is True
    assert body["features"] == list(VALID)
    assert body["model_uri"].endswith("@candidate")


def test_welcome_without_model(broken_client):
    assert broken_client.get("/welcome").json()["ok"] is False


def test_version_overrides_alias(load_app, model):
    loader = MagicMock(return_value=model)
    module = load_app(loader, version="3")
    assert module.model_uri.endswith("/3")
    loader.assert_called_once_with(module.model_uri)


@pytest.mark.parametrize("name, loaded", [("client", True), ("broken_client", False)])
def test_health(request, name, loaded):
    body = request.getfixturevalue(name).get("/health/7").json()
    assert body["model_loaded"] is loaded
    assert body["parameter"] == 7


def test_health_rejects_non_integer(client):
    assert client.get("/health/abc").status_code == 422


@pytest.mark.parametrize("prob, label", [(0.49, 0), (0.5, 1), (0.8, 1)])
def test_predict(client, model, prob, label):
    model.predict.return_value = [prob]
    response = client.post("/predict/", json=VALID)
    assert response.status_code == 200
    assert response.json()["delay_probability"] == prob
    assert response.json()["predicted_delayed"] == label


def test_model_receives_expected_features(client, model):
    client.post("/predict/", json=VALID)
    df = model.predict.call_args.args[0]
    assert list(df.columns) == list(VALID)
    assert len(df) == 1
    assert df["dep_part_of_day"].dtype.name == "category"


def test_prepare_features_fills_missing_and_drops_extra(app_ok, model):
    model.feature_name.return_value = ["distance", "missing"]
    df = app_ok._prepare_features(LightGbmInput(**VALID))
    assert list(df.columns) == ["distance", "missing"]
    assert df["missing"].isna().all()


@pytest.mark.parametrize("body", [{}, {**VALID, "is_weekend": 2}])
def test_predict_rejects_bad_input(client, model, body):
    assert client.post("/predict/", json=body).status_code == 422
    model.predict.assert_not_called()


def test_predict_without_model(broken_client):
    assert broken_client.post("/predict/", json=VALID).status_code == 503