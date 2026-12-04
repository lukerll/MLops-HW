#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
NS=${1:?Укажите отдельный namespace}
IMAGE=${2:-ghcr.io/lukerll/mlops-hw:v2.0.0}
if kubectl get namespace "$NS" >/dev/null 2>&1; then
  echo "Namespace уже существует. Выберите новый для изолированной проверки." >&2
  exit 1
fi
kubectl create namespace "$NS"
# Пароль передается через stdin, не записывается в исходники или отчет.
python3 - <<'PYSECRET' | kubectl -n "$NS" apply -f -
import json,secrets
print(json.dumps({'apiVersion':'v1','kind':'Secret','metadata':{'name':'inference-db'},'type':'Opaque','stringData':{'password':secrets.token_urlsafe(32)}}))
PYSECRET
kubectl -n "$NS" apply -f k8s/00-config.yaml -f k8s/01-pvc.yaml -f k8s/01-storage-anchor.yaml -f k8s/02-job.yaml
kubectl -n "$NS" wait --for=condition=complete job/model-download --timeout=300s
kubectl -n "$NS" apply -f k8s/06-db.yaml -f k8s/07-db-service.yaml
kubectl -n "$NS" rollout status deployment/redis --timeout=180s
kubectl -n "$NS" exec deployment/redis -- sh -c 'REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli SET mnist:gain 1'
# При локальной проверке образ можно заменить, не редактируя исходный манифест.
python3 - "$IMAGE" <<'PYIMAGE' | kubectl -n "$NS" apply -f -
import json,sys
p=json.load(open('k8s/03-deployment.yaml'))
p['spec']['template']['spec']['containers'][0]['image']=sys.argv[1]
print(json.dumps(p))
PYIMAGE
kubectl -n "$NS" apply -f k8s/04-service.yaml
kubectl -n "$NS" rollout status deployment/inference --timeout=300s
kubectl -n "$NS" apply -f k8s/05-hpa.yaml
