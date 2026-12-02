import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model import Add, Div, Reshape
import onnx


@pytest.fixture
def client():
    with TestClient(create_app()) as client:
        yield client


@pytest.fixture
def payload(client):
    meta = client.get('/v2/models/mnist').json()['inputs'][0]
    return {'id': 'test-1', 'inputs': [{**meta, 'data': [0.0] * 784}]}


def test_metadata_and_health(client):
    assert client.get('/v2').json()['extensions'] == []
    for path in ['/v2/health/live', '/v2/health/ready', '/v2/models/mnist/ready',
                 '/v2/models/mnist/versions/1/ready']:
        assert client.get(path).status_code == 200
    assert client.get('/v2/models/mnist').json() == client.get('/v2/models/mnist/versions/1').json()


@pytest.mark.parametrize('path', ['/v2/models/mnist/infer', '/v2/models/mnist/versions/1/infer'])
def test_inference(client, payload, path):
    response = client.post(path, json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body['id'] == 'test-1'
    assert body['model_version'] == '1'
    output = body['outputs'][0]
    assert output['shape'] == [1, 10]
    assert output['datatype'] == 'FP32'
    # Для нулевого изображения результат совпадает со смещением выходного слоя.
    np.testing.assert_allclose(output['data'], [-.0448560268,.00779166119,.0681008175,
        .0299937408,-.126409635,.14021875,-.0552849025,-.0493838154,.0843220502,-.0545404144])
    payload['inputs'][0]['data'] = [255.0] * 784
    different = client.post(path, json=payload).json()['outputs'][0]['data']
    assert not np.allclose(output['data'], different)


@pytest.mark.parametrize('field,value', [('shape',[1,1,14,56]), ('shape',[True,1,28,28]),
    ('shape',[-1,1,28,28]), ('datatype','INT64'), ('name','wrong'),
    ('data',[0]*783), ('data',[0]*785), ('data',['0']*784),
    ('data',[True]*784), ('data',[None]*784), ('data',[1e100]*784),
    ('data',[[0]*28]*28)])
def test_invalid_tensor(client, payload, field, value):
    payload['inputs'][0][field] = value
    r = client.post('/v2/models/mnist/infer', json=payload)
    assert r.status_code == 400
    assert isinstance(r.json()['error'], str)
    assert client.get('/v2/health/ready').status_code == 200


@pytest.mark.parametrize('body', [{}, [], None, {'inputs': []}, {'inputs': [None]}])
def test_invalid_body(client, body):
    r = client.post('/v2/models/mnist/infer', json=body)
    assert r.status_code == 400
    assert 'error' in r.json()


def test_output_selection(client, payload):
    name = client.get('/v2/models/mnist').json()['outputs'][0]['name']
    payload['outputs'] = [{'name': name}]
    assert client.post('/v2/models/mnist/infer', json=payload).status_code == 200
    payload['outputs'] = [{'name': 'bad'}]
    assert client.post('/v2/models/mnist/infer', json=payload).status_code == 400
    payload['outputs'] = [{'name': name}, {'name': name}]
    assert client.post('/v2/models/mnist/infer', json=payload).status_code == 400


def test_unknown_model_version(client, payload):
    for path in ['/v2/models/missing', '/v2/models/mnist/versions/2']:
        assert client.get(path).status_code == 404
        assert client.get(path+'/ready').status_code == 404
        assert client.post(path+'/infer', json=payload).status_code == 404


def test_json_and_limits(client, payload):
    for raw in [b'{', b'\xff', b'{"inputs":NaN}', b'[[[[[[[', b'['*2000+b']'*2000]:
        r = client.post('/v2/models/mnist/infer', content=raw, headers={'Content-Type':'application/json'})
        assert r.status_code == 400
        assert 'error' in r.json()
    r = client.post('/v2/models/mnist/infer', content=b'x'*65537)
    assert r.status_code == 413
    assert 'error' in r.json()
    payload['parameters'] = {'unsupported': True}
    assert client.post('/v2/models/mnist/infer', json=payload).status_code == 400


def test_parallel_and_fuzz(client, payload):
    rng = np.random.default_rng(42)
    requests = []
    for i in range(20):
        body = copy.deepcopy(payload)
        body['inputs'][0]['data'] = rng.uniform(-255,255,784).tolist()
        requests.append(body)
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(lambda p: client.post('/v2/models/mnist/infer', json=p), requests))
    assert all(r.status_code == 200 for r in responses)
    assert all(np.isfinite(r.json()['outputs'][0]['data']).all() for r in responses)


def test_not_ready():
    with TestClient(create_app()) as client:
        client.app.state.model = None
        assert client.get('/v2/health/live').status_code == 200
        assert client.get('/v2/health/ready').status_code == 503


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        with TestClient(create_app(tmp_path/'missing.onnx')):
            pass


def test_legacy_operations():
    params = {'opsets': {'':1}, 'new_ops': {}, 'log': lambda *args: None}
    a = np.zeros((1, 2, 3, 3), dtype=np.float32)
    b = np.array([2,7], dtype=np.float32)
    op = Add(onnx.helper.make_node('Add',['a','b'],['c'],axis=1,broadcast=1), params)
    actual = op.run(a,b)[0]
    assert (actual[:,0] == 2).all() and (actual[:,1] == 7).all()
    div = Div(onnx.helper.make_node('Div',['a','b'],['c'],axis=0,broadcast=1),params)
    np.testing.assert_array_equal(div.run(b,np.array(255,dtype=np.float32))[0],b/255)
    reshape = Reshape(onnx.helper.make_node('Reshape',['a'],['b'],shape=[0,-1]),params)
    assert reshape.run(a)[0].shape == (1,18)
