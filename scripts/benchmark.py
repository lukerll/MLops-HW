"""Измерение времени ответа сервиса и потребления ресурсов контейнером."""
import argparse
import concurrent.futures
import json
import platform
import re
import math
import subprocess
import threading
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8080')
    parser.add_argument('--container', required=True)
    parser.add_argument('--docker', default='docker')
    parser.add_argument('--memory-gib', type=int, default=16)
    parser.add_argument('--seconds', type=float, default=60)
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--output', default='reports/load.json')
    args = parser.parse_args()
    if args.seconds < 1 or args.concurrency < 1 or args.memory_gib < 1:
        parser.error('seconds, concurrency and memory-gib must be positive')
    def docker(*cmd):
        return subprocess.check_output([args.docker, *cmd], text=True, timeout=30)
    info = json.loads(docker('inspect', args.container))[0]
    limits = info['HostConfig']
    if limits['NanoCpus'] != 4_000_000_000 or limits['Memory'] != args.memory_gib*1024**3:
        raise SystemExit(f'Container must have --cpus=4 --memory={args.memory_gib}g')
    server = json.loads(docker('info', '--format', '{{json .}}'))
    if server['NCPU'] < 4 or server['MemTotal'] < args.memory_gib*1024**3:
        raise SystemExit('Docker VM has fewer resources than requested; increase resources or explicitly select a smaller memory-gib')
    with urllib.request.urlopen(args.url+'/v2/models/mnist', timeout=10) as response:
        meta = json.load(response)['inputs'][0]
    # Используем воспроизводимое ненулевое изображение для вычисления предсказаний.
    raw = json.dumps({'inputs': [{**meta, 'data': [float(i%256) for i in range(784)]}]}).encode()
    def request():
        started = time.perf_counter()
        try:
            req = urllib.request.Request(args.url+'/v2/models/mnist/infer', raw, {'Content-Type':'application/json'})
            with urllib.request.urlopen(req, timeout=30) as response:
                output = json.load(response)['outputs'][0]
                if output['shape'] != [1,10] or len(output['data']) != 10 or not all(type(v) in (float,int) and math.isfinite(v) for v in output['data']):
                    raise ValueError('Invalid output')
            status = '200'
        except Exception as exc:
            status = type(exc).__name__+': '+str(exc)
        return (time.perf_counter()-started)*1000, status
    for _ in range(20):
        if request()[1] != '200':
            raise SystemExit('Warmup failed')
    stop = threading.Event()
    samples = []
    def sample():
        while not stop.is_set():
            try:
                entry = json.loads(docker('stats', '--no-stream', '--format', '{{json .}}', args.container))
                samples.append({'time': time.time(), **entry})
            except Exception as exc:
                samples.append({'error':str(exc)})
            stop.wait(1)
    sampler = threading.Thread(target=sample)
    sampler.start()
    started = time.perf_counter()
    deadline = started+args.seconds
    def worker():
        measurements = []
        while time.perf_counter() < deadline:
            measurements.append(request())
        return measurements
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            records = [item for group in pool.map(lambda _:worker(), range(args.concurrency)) for item in group]
        elapsed = time.perf_counter()-started
    finally:
        stop.set()
        sampler.join()
    latency = sorted(value for value, _ in records)
    def percentile(p):
        x = (len(latency)-1)*p
        low = int(x)
        return latency[low]+(latency[min(low+1,len(latency)-1)]-latency[low])*(x-low)
    statuses = Counter(status for _,status in records)
    def memory_bytes(text):
        match = re.fullmatch(r"([0-9.]+)\s*(B|KiB|MiB|GiB|TiB|kB|MB|GB)", text.strip())
        if not match:
            raise ValueError(f'Unknown memory unit: {text}')
        factors = {'B':1,'KiB':1024,'MiB':1024**2,'GiB':1024**3,'TiB':1024**4,'kB':1000,'MB':1000**2,'GB':1000**3}
        return round(float(match[1])*factors[match[2]])
    good_samples = [s for s in samples if 'error' not in s]
    cpu = [float(s['CPUPerc'].rstrip('%')) for s in good_samples]
    memory = [memory_bytes(s['MemUsage'].split('/')[0]) for s in good_samples]
    resources = {'sample_count':len(good_samples),
                 'cpu_mean_percent':sum(cpu)/len(cpu) if cpu else None,
                 'cpu_peak_percent':max(cpu) if cpu else None,
                 'memory_mean_bytes':sum(memory)/len(memory) if memory else None,
                 'memory_peak_bytes':max(memory) if memory else None}
    report = {'utc':datetime.now(timezone.utc).isoformat(), 'duration_s':elapsed,
              'concurrency':args.concurrency, 'assignment_4cpu_16gib':args.memory_gib == 16, 'requests':len(records), 'rps':len(records)/elapsed,
              'successful_rps':statuses['200']/elapsed, 'errors':len(records)-statuses['200'],
              'statuses':dict(statuses), 'latency_all_ms':{str(p):percentile(p/100) for p in (50,95,99)},
              'environment':{'client':platform.platform(),'python':platform.python_version(),
                             'docker_server':{k:server.get(k) for k in ('ServerVersion','Architecture','OperatingSystem','NCPU','MemTotal')},
                             'image':info['Image'],'limits':{k:limits[k] for k in ('NanoCpus','Memory')},
                             'container_platform':info['Platform']},
              'resource_summary':resources, 'resource_samples':samples, 'latency_samples_ms':latency,
              'method':'20 warmups, closed loop, client on host, percentiles include errors; Docker CPU 400% equals 4 cores'}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('resource_samples','environment','latency_samples_ms')}, indent=2))
    if report['errors'] or not samples or any('error' in s for s in samples):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
