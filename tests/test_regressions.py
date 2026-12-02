import copy
import json
import random

import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.main import create_app


@pytest.fixture(scope='module')
def client():
    with TestClient(create_app()) as value:
        yield value


def body(client, data):
    meta = client.get('/v2/models/mnist').json()['inputs'][0]
    return {'id': 'цифра 🐈', 'inputs': [{**meta, 'data': data}]}


def test_nested_equivalence(client):
    values = np.random.default_rng(42).uniform(-255, 255, 784).astype(np.float32)
    flat = client.post('/v2/models/mnist/infer', json=body(client, values.tolist()))
    nested = client.post('/v2/models/mnist/infer', json=body(client, values.reshape(1,1,28,28).tolist()))
    assert flat.status_code == nested.status_code == 200
    assert flat.json() == nested.json()


@pytest.mark.parametrize('value', [float(np.finfo(np.float32).max), -float(np.finfo(np.float32).max), 1e-45, -1e-45, 0.0])
def test_extremes(client, value):
    response = client.post('/v2/models/mnist/infer', json=body(client, [value]*784))
    assert response.status_code in (200, 400)
    if response.status_code == 200:
        assert np.isfinite(response.json()['outputs'][0]['data']).all()
    else:
        assert 'non-finite model output' in response.json()['error']
    assert client.get('/v2/health/ready').status_code == 200


@pytest.mark.parametrize('field', ['id', 'unknown'])
def test_surrogate(client, field):
    payload = body(client, [0]*784)
    payload[field] = '\ud800'
    response = client.post('/v2/models/mnist/infer', content=json.dumps(payload))
    assert response.status_code == 400
    assert isinstance(response.json()['error'], str)


def test_seeded_fuzz(client):
    rng = random.Random(20261202)
    mutations = [None, True, 'текст 🐈', {}, [], [0]*783, [0]*785, [[0]*784], [1e100]*784,
                 [[[ [0]*27 for _ in range(28) ]]], [False]*784]
    for _ in range(200):
        data = rng.choice(mutations) if rng.random() < .7 else [rng.uniform(-1e4,1e4) for _ in range(784)]
        response = client.post('/v2/models/mnist/infer', json=body(client, copy.deepcopy(data)))
        assert response.status_code == (200 if isinstance(data, list) and len(data)==784 and type(data[0]) is float and abs(data[0])<1e5 else 400)
        assert 'outputs' in response.json() if response.status_code == 200 else 'error' in response.json()
    assert client.get('/v2/health/ready').status_code == 200


@pytest.mark.parametrize('data', [np.zeros((1,1,14,56)).tolist(), np.zeros((28,28)).tolist(),
                                  np.zeros((1,28,28)).tolist(), [[[([0]*28 if i else [0]*27) for i in range(28)]]]])
def test_invalid_nested_shape(client, data):
    response = client.post('/v2/models/mnist/infer', json=body(client, data))
    assert response.status_code == 400
    assert isinstance(response.json()['error'], str)


def test_unicode_validation_location(client):
    payload = body(client, [0]*784)
    payload['лишнее 🐈'] = True
    response = client.post('/v2/models/mnist/infer', json=payload)
    assert response.status_code == 400
    assert 'лишнее 🐈' in response.json()['error']


@pytest.mark.parametrize('token', ['NaN', 'Infinity', '-Infinity', '1e1000'])
def test_nonfinite_json(client, token):
    raw = json.dumps(body(client, [0]*784)).replace('"data": [0,', '"data": ['+token+',', 1)
    response = client.post('/v2/models/mnist/infer', content=raw, headers={'Content-Type':'application/json'})
    assert response.status_code == 400
    assert 'error' in response.json()


def test_original_model_hash():
    import hashlib
    from pathlib import Path
    model = Path(__file__).resolve().parents[1]/'model/mnist-1.onnx'
    assert hashlib.sha256(model.read_bytes()).hexdigest() == '22239f3fcc38f34d02eecd6869aed15b93f8e3e1125dda48990d244a5e113d49'


def test_schema_mutation_fuzz(client):
    rng = random.Random(1701)
    malformed = [None, [], {}, True, 'ошибка 🐈', 42, -1, 1e100]
    fields = ['id', 'inputs', 'outputs', 'parameters']
    tensor_fields = ['name', 'shape', 'datatype', 'parameters', 'data']
    for _ in range(250):
        payload = body(client, [0]*784)
        if rng.random() < .5:
            key = rng.choice(fields)
            payload[key] = rng.choice(malformed)
        else:
            payload['inputs'][0][rng.choice(tensor_fields)] = rng.choice(malformed)
        response = client.post('/v2/models/mnist/infer', json=payload)
        assert response.status_code in (200, 400)
        assert isinstance(response.json().get('error'), str) if response.status_code == 400 else 'outputs' in response.json()
    for _ in range(100):
        raw = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 256)))
        response = client.post('/v2/models/mnist/infer', content=raw, headers={'Content-Type':'application/json'})
        assert response.status_code == 400
        assert isinstance(response.json()['error'], str)
    assert client.get('/v2/health/ready').status_code == 200
