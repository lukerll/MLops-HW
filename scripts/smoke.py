"""Проверка работающего сервиса, которая также используется при автоматической сборке."""
import json
import sys
import time
from urllib.request import Request, urlopen

base = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8080'
for attempt in range(30):
    try:
        with urlopen(base+'/v2/health/ready', timeout=2) as response:
            assert response.status == 200
        break
    except (OSError, AssertionError):
        if attempt == 29:
            raise
        time.sleep(1)
with urlopen(base+'/v2/models/mnist', timeout=5) as response:
    metadata = json.load(response)
payload = {'id':'smoke', 'inputs':[{**metadata['inputs'][0], 'data':[0.0]*784}]}
request = Request(base+'/v2/models/mnist/infer', data=json.dumps(payload).encode(),
                  headers={'Content-Type':'application/json'})
with urlopen(request, timeout=10) as response:
    result = json.load(response)
assert result['id'] == 'smoke'
assert result['outputs'][0]['shape'] == [1,10]
assert len(result['outputs'][0]['data']) == 10
print(json.dumps(result, indent=2))

# Проверяем вложенные массивы, символы Unicode и сообщения об ошибках через веб-сервис.
import copy
import math
from urllib.error import HTTPError
nested = copy.deepcopy(payload)
nested['id'] = 'проверка 🐈'
nested['inputs'][0]['data'] = [[[[0.0]*28 for _ in range(28)]]]
request = Request(base+'/v2/models/mnist/infer', json.dumps(nested).encode(),
                  {'Content-Type':'application/json'})
with urlopen(request, timeout=10) as response:
    actual = json.load(response)
assert actual['id'] == nested['id']
assert actual['outputs'] == result['outputs']
assert all(math.isfinite(x) for x in actual['outputs'][0]['data'])
for raw in [b'{', json.dumps({**payload, 'лишнее 🐈': True}).encode(),
            json.dumps({**payload, 'id': '\ud800'}).encode()]:
    try:
        urlopen(Request(base+'/v2/models/mnist/infer', raw, {'Content-Type':'application/json'}), timeout=10)
    except HTTPError as exc:
        assert exc.code == 400
        assert isinstance(json.load(exc)['error'], str)
    else:
        raise AssertionError('Malformed request accepted')
print('HTTP smoke: flat, nested, Unicode and validation passed')
