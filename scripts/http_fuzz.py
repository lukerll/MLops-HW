"""Воспроизводимая проверка работающего сервиса на корректных и испорченных запросах."""
import argparse
import copy
import json
import math
import random
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8080')
    args = parser.parse_args()
    with urlopen(args.url+'/v2/models/mnist', timeout=10) as response:
        meta = json.load(response)['inputs'][0]
    base = {'id':'тест 🐈','inputs':[{**meta,'data':[0.0]*784}]}
    counts = {}
    def send(payload, expected):
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        req = Request(args.url+'/v2/models/mnist/infer', raw, {'Content-Type':'application/json'})
        try:
            with urlopen(req, timeout=30) as response:
                status, result = response.status, json.load(response)
        except HTTPError as exc:
            status, result = exc.code, json.load(exc)
        assert status in expected, (status,result)
        counts[str(status)] = counts.get(str(status),0)+1
        if status==200:
            assert result['outputs'][0]['shape']==[1,10]
            assert len(result['outputs'][0]['data'])==10
            assert all(math.isfinite(x) for x in result['outputs'][0]['data'])
        else:
            assert isinstance(result['error'],str)
        return result
    flat = send(base,{200})
    nested = copy.deepcopy(base)
    nested['inputs'][0]['data']=[[[[0.0]*28 for _ in range(28)]]]
    assert send(nested,{200})==flat
    rng = random.Random(20261202)
    for _ in range(100):
        payload = copy.deepcopy(base)
        payload['inputs'][0]['data']=[rng.uniform(-1e4,1e4) for _ in range(784)]
        send(payload,{200})
    invalid = [None,True,'строка',{},[],[0]*783,[0]*785,[[0]*784],[1e100]*784,[False]*784]
    for _ in range(200):
        payload = copy.deepcopy(base)
        payload['inputs'][0]['data']=rng.choice(invalid)
        send(payload,{400})
    for _ in range(100):
        send(bytes(rng.randrange(256) for _ in range(rng.randrange(1,256))),{400})
    for value in (3.4028234663852886e38,-3.4028234663852886e38,1e-45,-1e-45):
        payload=copy.deepcopy(base)
        payload['inputs'][0]['data']=[value]*784
        result=send(payload,{200,400})
        if 'error' in result:
            assert 'non-finite model output' in result['error']
    payload = copy.deepcopy(base)
    payload['id']='\ud800'
    send(payload,{400})
    send(b'x'*65537,{413})
    with urlopen(args.url+'/v2/health/ready',timeout=10) as response:
        assert response.status==200
    print(json.dumps({'seed':20261202,'requests':sum(counts.values()),'statuses':counts,'unexpected_errors':0},indent=2))


if __name__=='__main__':
    main()
