import json
import os
import urllib.request
from pathlib import Path

base=os.getenv('BASE_URL','http://127.0.0.1:28080')
name=os.getenv('MODEL_NAME','mnist')
version=os.getenv('MODEL_VERSION','1')
def get(path):
    with urllib.request.urlopen(base+path,timeout=10) as r:return json.load(r)
assert get('/v2/health/ready')['ready']
meta=get('/v2/models/'+name)
assert meta['name']==name and meta['versions']==[version]
body=Path('examples/infer.json').read_bytes()
with urllib.request.urlopen(urllib.request.Request(base+'/v2/models/'+name+'/infer',data=body,headers={'Content-Type':'application/json'}),timeout=15) as r:
    result=json.load(r)
assert result['model_name']==name and result['model_version']==version
assert result['outputs'][0]['shape']==[1,10]
print(json.dumps({'metadata':meta,'inference':result},ensure_ascii=False))
