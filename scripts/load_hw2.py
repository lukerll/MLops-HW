"""Нагрузка реальным inference, стандартная библиотека Python."""
import argparse
import concurrent.futures
import json
import time
import urllib.request

p=argparse.ArgumentParser()
p.add_argument('--url', default='http://inference:8080/v2/models/mnist/infer')
p.add_argument('--seconds',type=int,default=180)
p.add_argument('--workers',type=int,default=12)
a=p.parse_args()
body=json.dumps({'inputs':[{'name':'Input73','shape':[1,1,28,28],'datatype':'FP32','data':[255.0]*784}]}).encode()
end=time.monotonic()+a.seconds

def worker(_):
    ok=bad=0
    while time.monotonic()<end:
        try:
            with urllib.request.urlopen(urllib.request.Request(a.url,data=body,headers={'Content-Type':'application/json'}),timeout=15) as r:
                result=json.load(r)
                assert result['outputs'][0]['shape']==[1,10]
            ok+=1
        except Exception:
            bad+=1
    return ok,bad

with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
    results=list(pool.map(worker,range(a.workers)))
print(json.dumps({'success':sum(x[0] for x in results),'errors':sum(x[1] for x in results),'seconds':a.seconds,'workers':a.workers}))
