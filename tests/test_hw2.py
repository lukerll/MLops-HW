import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from app.main import create_app


def test_config_and_version(monkeypatch):
    monkeypatch.setenv('MODEL_NAME', 'renamed')
    monkeypatch.setenv('MODEL_VERSION', '2')
    monkeypatch.setenv('SERVER_VERSION', '2.0.1')
    monkeypatch.setenv('MODEL_PATH', str(Path('model/mnist-1.onnx').resolve()))
    with TestClient(create_app()) as c:
        assert c.get('/v2/health/ready').status_code == 200
        assert c.get('/v2').json()['version'] == '2.0.1'
        assert c.get('/v2/models/renamed').json()['versions'] == ['2']
        assert c.get('/v2/models/mnist').status_code == 404
        assert c.get('/v2/models/renamed/versions/1').status_code == 404
        payload = json.loads(Path('examples/infer.json').read_text())
        r = c.post('/v2/models/renamed/infer', json=payload)
        assert r.status_code == 200
        assert r.json()['model_version'] == '2'


def test_database_feature_changes_prediction(monkeypatch):
    payload = json.loads(Path('examples/infer-db.json').read_text())
    with TestClient(create_app()) as c:
        monkeypatch.setattr('app.main.feature_gain', lambda: 0.0)
        zero = c.post('/v2/models/mnist/infer', json=payload)
        monkeypatch.setattr('app.main.feature_gain', lambda: 1.0)
        one = c.post('/v2/models/mnist/infer', json=payload)
        assert zero.status_code == one.status_code == 200
        assert zero.json()['outputs'] != one.json()['outputs']
        def unavailable():
            raise OSError('unavailable')
        monkeypatch.setattr('app.main.feature_gain', unavailable)
        assert c.post('/v2/models/mnist/infer', json=payload).status_code == 503
        payload['parameters'] = {}
        assert c.post('/v2/models/mnist/infer', json=payload).status_code == 200


def test_missing_model_never_ready(tmp_path):
    with pytest.raises(Exception):
        with TestClient(create_app(tmp_path / 'missing.onnx')):
            pass
