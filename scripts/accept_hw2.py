"""Проверка сервиса в отдельном namespace."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

p=argparse.ArgumentParser()
p.add_argument('namespace')
p.add_argument('--second-image',default='mlops-hw2:v2.0.1')
p.add_argument('--only',help='Имена повторяемых проверок через запятую, остальные результаты сохраняются')
p.add_argument('--port',type=int,default=28080)
p.add_argument('--skip-hpa',action='store_true')
a=p.parse_args()
if not a.namespace.startswith('mlops-hw2-'):
    p.error('Имя namespace должно начинаться с mlops-hw2-.')
root=Path(__file__).resolve().parents[1]
os.chdir(root)
out=root/'reports'/'hw2-live';out.mkdir(parents=True,exist_ok=True)
log=(out/'commands.log').open('a',buffering=1)
results=json.loads((out/'results.json').read_text()) if a.only and (out/'results.json').exists() else {}
def k(*args,json_result=False):
    cmd=['kubectl','-n',a.namespace,*args]
    r=subprocess.run(cmd,text=True,capture_output=True,timeout=360)
    log.write('$ '+' '.join(cmd)+'\n'+r.stdout+r.stderr+'\n')
    if r.returncode:raise RuntimeError('kubectl failed: '+' '.join(args))
    return json.loads(r.stdout) if json_result else r.stdout

def wait(predicate,timeout=180):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        value=predicate()
        if value:return value
        time.sleep(5)
    raise TimeoutError('Condition not met')

def pods():return k('get','pods','-l','app=inference','-o','json',json_result=True)['items']
def ready():
    ps=[x for x in pods() if not x['metadata'].get('deletionTimestamp')]
    return len(ps)==2 and all(any(c['type']=='Ready' and c['status']=='True' for c in x.get('status',{}).get('conditions',[])) for x in ps)

def http(path,body=None):
    req=urllib.request.Request('http://127.0.0.1:'+str(a.port)+path,data=json.dumps(body).encode() if body else None,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=10) as r:return json.load(r)

def record(name,fn):
    try:
        data=fn();results[name]={'status':'passed','evidence':data}
    except Exception as e:
        results[name]={'status':'failed','error':str(e)}
    (out/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
    labels = {
        'deployment_2': 'Две реплики и ресурсы',
        'service_2': 'Доступ к сервису и запросы',
        'configmap_2': 'Изменение настроек модели',
        'pvc_job_2': 'Хранение и сохранность модели',
        'probes_2': 'Восстановление реплик',
        'rollout_1': 'Обновление и откат',
        'database_1': 'База и изменение результата',
        'hpa_1': 'Автоматическое изменение числа реплик',
    }
    status = 'пройдено' if results[name]['status'] == 'passed' else 'ошибка'
    print(f'{labels.get(name, name)}: {status}', flush=True)

pf=None
pf_log=(out/'port-forward.log').open('a')
def forward():
    global pf
    if pf:pf.terminate();pf.wait(timeout=10)
    pf=subprocess.Popen(['kubectl','-n',a.namespace,'port-forward','service/inference',str(a.port)+':8080','--address=127.0.0.1'],stdout=pf_log,stderr=subprocess.STDOUT)
    def available():
        try:return http('/v2/health/ready')
        except Exception:return False
    wait(available,45)

payload=json.loads((root/'examples/infer.json').read_text())
def baseline():
    wait(ready)
    d=k('get','deployment','inference','-o','json',json_result=True)
    c=d['spec']['template']['spec']['containers'][0]
    assert c['resources']['requests']['cpu'] and c['resources']['limits']['memory']
    assert ':latest' not in c['image']
    return {'ready':2,'image':c['image'],'resources':c['resources']}

def service():
    assert k('get','service','inference','-o','json',json_result=True)['spec']['type']=='ClusterIP'
    k('run','dns-check','--image=python:3.12.13-slim','--restart=Never','--command','--','python','-c',"import socket,urllib.request; print(socket.gethostbyname('inference'));print(urllib.request.urlopen('http://inference:8080/v2/models/mnist').read().decode())")
    k('wait','--for=jsonpath={.status.phase}=Succeeded','pod/dns-check','--timeout=180s')
    dns=k('logs','dns-check');forward()
    r=http('/v2/models/mnist/infer',payload)
    assert r['outputs'][0]['shape']==[1,10]
    return {'dns':dns,'metadata':http('/v2/models/mnist'),'inference':r}

def config():
    d=k('get','deployment','inference','-o','json',json_result=True)
    assert {'configMapRef':{'name':'inference-config'}} in d['spec']['template']['spec']['containers'][0]['envFrom']
    try:
        k('patch','configmap','inference-config','--type=merge','-p',json.dumps({'data':{'MODEL_NAME':'mnist-renamed'}}))
        k('rollout','restart','deployment/inference'); k('rollout','status','deployment/inference','--timeout=180s');forward()
        result=http('/v2/models/mnist-renamed');assert result['name']=='mnist-renamed'
        assert http('/v2/models/mnist-renamed/infer',payload)['model_name']=='mnist-renamed'
        return result
    finally:
        k('patch','configmap','inference-config','--type=merge','-p',json.dumps({'data':{'MODEL_NAME':'mnist'}}))
        k('rollout','restart','deployment/inference');k('rollout','status','deployment/inference','--timeout=180s');forward()

sha='22239f3fcc38f34d02eecd6869aed15b93f8e3e1125dda48990d244a5e113d49'
def volume():
    job=k('get','job','model-download','-o','json',json_result=True);assert job['status']['succeeded']==1
    initial=job['metadata']['uid']; evidence=[]; original_mtime=None
    for pod in pods():
        name=pod['metadata']['name']
        ro=pod['spec']['containers'][0]['volumeMounts'][0]['readOnly'];assert ro
        code="import hashlib,json,urllib.request;from pathlib import Path;p=Path('/models/mnist-1.onnx');print(json.dumps({'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'mtime_ns':p.stat().st_mtime_ns}));r=urllib.request.Request('http://127.0.0.1:8080/v2/models/mnist/infer',data="+repr(json.dumps(payload).encode())+",headers={'Content-Type':'application/json'});print(urllib.request.urlopen(r).read().decode())"
        output=k('exec',name,'--','python','-c',code);assert sha in output;evidence.append(output)
        stamp=json.loads(output.splitlines()[0])['mtime_ns']
        if original_mtime is None: original_mtime=stamp
        assert stamp==original_mtime
    victim=pods()[0]['metadata']['name']; k('delete','pod',victim);wait(ready);forward()
    assert k('get','job','model-download','-o','json',json_result=True)['metadata']['uid']==initial
    new=[p for p in pods() if p['metadata']['name']!=victim]
    for pod in new:
        output=k('exec',pod['metadata']['name'],'--','python','-c',"import hashlib;from pathlib import Path;p=Path('/models/mnist-1.onnx');print(hashlib.sha256(p.read_bytes()).hexdigest(),p.stat().st_mtime_ns)")
        assert sha in output and int(output.split()[-1])==original_mtime;evidence.append(output)
    return {'job_uid':initial,'job_logs':k('logs','job/model-download'),'replicas':evidence}

def probes():
    d=k('get','deployment','inference','-o','json',json_result=True);c=d['spec']['template']['spec']['containers'][0]
    assert c['readinessProbe']['httpGet']['path']=='/v2/health/ready'
    assert c['livenessProbe']['httpGet']['path']=='/v2/health/live'
    before=[p['metadata']['uid'] for p in pods()]; k('delete','pod',pods()[0]['metadata']['name']);wait(ready);forward()
    after=[p['metadata']['uid'] for p in pods()];assert set(after)!=set(before)
    return {'before':before,'after':after,'ready':2}

def rollout():
    before=http('/v2')
    try:
        k('set','image','deployment/inference','inference='+a.second_image);k('rollout','status','deployment/inference','--timeout=180s');forward()
        second=http('/v2');meta=http('/v2/models/mnist'); assert second['version']!=before['version'] and meta['versions']==['2']
    finally:
        k('rollout','undo','deployment/inference');k('rollout','status','deployment/inference','--timeout=180s');forward()
    restored=http('/v2');assert restored==before
    return {'before':before,'updated':second,'model_updated':meta,'rollback':restored}

def database():
    payload_db=json.loads((root/'examples/infer-db.json').read_text());values={};per_pod={}
    for gain in ('0','1'):
        k('exec','deployment/redis','--','sh','-c','REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli SET mnist:gain '+gain)
        values[gain]=http('/v2/models/mnist/infer',payload_db)
        per_pod[gain]={}
        for pod in pods():
            code="import json,urllib.request;r=urllib.request.Request('http://127.0.0.1:8080/v2/models/mnist/infer',data="+repr(json.dumps(payload_db).encode())+",headers={'Content-Type':'application/json'});print(urllib.request.urlopen(r).read().decode())"
            per_pod[gain][pod['metadata']['name']]=json.loads(k('exec',pod['metadata']['name'],'--','python','-c',code))
    assert values['0']['outputs']!=values['1']['outputs']
    assert per_pod['0'].keys()==per_pod['1'].keys()
    assert all(per_pod['0'][n]['outputs']!=per_pod['1'][n]['outputs'] for n in per_pod['0'])
    # AUTH проверяется отдельно без вывода пароля.
    unauthorized=k('exec','deployment/redis','--','redis-cli','GET','mnist:gain');assert 'NOAUTH' in unauthorized
    secret=k('get','secret','inference-db','-o','jsonpath={.type}');assert secret=='Opaque'
    return {'responses':values,'each_replica':per_pod,'unauthenticated':unauthorized,'secret_type':secret}

def hpa():
    samples=[]
    code=(root/'scripts/load_hw2.py').read_text()
    k('run','inference-load','--image=python:3.12.13-slim','--restart=Never','--command','--','python','-c',code,'--seconds','180','--workers','16')
    try:
        def scaled():
            d=k('get','hpa','inference','-o','json',json_result=True);samples.append({'time':time.time(),'status':d.get('status',{})})
            return d.get('status',{}).get('currentReplicas')==3 and k('get','deployment','inference','-o','json',json_result=True).get('status',{}).get('readyReplicas')==3
        wait(scaled,240)
        k('wait','--for=jsonpath={.status.phase}=Succeeded','pod/inference-load','--timeout=240s')
        load=k('logs','inference-load')
        wait(ready,300)
        samples.append({'time':time.time(),'status':k('get','hpa','inference','-o','json',json_result=True).get('status',{})})
        return {'samples':samples,'load':load,'ready_after':2}
    finally:
        (out/'hpa-samples.json').write_text(json.dumps(samples,indent=2)+'\n')

try:
    for name,fn in [('deployment_2',baseline),('service_2',service),('configmap_2',config),('pvc_job_2',volume),('probes_2',probes),('rollout_1',rollout),('database_1',database)]:
        if a.only and name not in a.only.split(','):continue
        if name=='database_1' and pf is None:forward()
        record(name,fn)
    if not a.skip_hpa and (not a.only or 'hpa_1' in a.only.split(',')):record('hpa_1',hpa)
    k('get','pods','-o','wide');k('get','events','--sort-by=.lastTimestamp');k('logs','deployment/inference','--all-pods=true','--tail=100')
finally:
    if pf:pf.terminate();pf.wait(timeout=10)
    log.close();pf_log.close()
if any(x['status'] != 'passed' for x in results.values()):
    print('Есть ошибки. Подробности записаны в reports/hw2-live/results.json.', flush=True)
    raise SystemExit(1)
print('Все выбранные проверки пройдены. Результаты записаны в reports/hw2-live/results.json.', flush=True)
