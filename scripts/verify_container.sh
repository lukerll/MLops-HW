#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
DOCKER_BIN=${DOCKER_BIN:-docker}
IMAGE=${IMAGE:-mlops-hw1:verification}
MEMORY_GIB=${MEMORY_GIB:-16}
PORT=${PORT:-0}
export PATH="$(dirname "$(command -v "$DOCKER_BIN")"):$PATH"
mkdir -p reports
"$DOCKER_BIN" version > reports/docker-version.txt
"$DOCKER_BIN" info > reports/docker-info.txt
"$DOCKER_BIN" build -t "$IMAGE" . 2>&1 | tee reports/docker-build.txt
size=$("$DOCKER_BIN" image inspect "$IMAGE" --format '{{.Size}}')
printf '%s\n' "$size" > reports/image-size-bytes.txt
test "$size" -lt 1000000000
"$DOCKER_BIN" image inspect "$IMAGE" > reports/image-inspect.json
name="mnist-verify-$$"
trap '"$DOCKER_BIN" rm -f "$name" >/dev/null 2>&1 || true' EXIT
"$DOCKER_BIN" run -d --name "$name" --cpus=4 --memory="${MEMORY_GIB}g" -p "127.0.0.1:${PORT}:8080" "$IMAGE"
endpoint=$("$DOCKER_BIN" port "$name" 8080/tcp)
PORT=${endpoint##*:}
python3 scripts/smoke.py "http://127.0.0.1:${PORT}"
python3 scripts/http_fuzz.py --url "http://127.0.0.1:${PORT}"
# Сохраняем состав образа, включая системные пакеты и зависимости Python.
"$DOCKER_BIN" scout sbom --format spdx --output reports/sbom.spdx.json "local://$IMAGE"
python3 scripts/check_sbom.py reports/sbom.spdx.json > reports/sbom-check.txt
anonymous=$(mktemp -d)
# Проверяем скачивание существующего образа без сохранённых данных авторизации.
"$DOCKER_BIN" --config "$anonymous" pull --platform linux/amd64 ghcr.io/lukerll/mlops-hw1:latest 2>&1 | tee reports/anonymous-pull.txt
for concurrency in 1 4 16; do
  python3 scripts/benchmark.py --docker "$DOCKER_BIN" --container "$name" --url "http://127.0.0.1:${PORT}" --memory-gib "$MEMORY_GIB" --concurrency "$concurrency" --seconds 60 --output "reports/load-$concurrency.json"
done
"$DOCKER_BIN" logs "$name" > reports/container.log 2>&1
