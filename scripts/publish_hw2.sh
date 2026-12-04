#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${PUBLISH_HW2:-no} != yes ]]; then
  echo 'Для публикации подготовленных образов задайте PUBLISH_HW2=yes после проверки проекта.' >&2
  exit 1
fi
IMAGE=ghcr.io/lukerll/mlops-hw
python3 -m pytest -q
for release in v2.0.0 v2.0.1; do
  case "$release" in
    v2.0.0) model=1; server=2.0.0 ;;
    v2.0.1) model=2; server=2.0.1 ;;
  esac
  docker buildx build --platform linux/amd64,linux/arm64 \
    --build-arg MODEL_VERSION="$model" --build-arg SERVER_VERSION="$server" \
    --sbom=true --provenance=mode=max --tag "$IMAGE:$release" --push .
done
# Публичная видимость пакета задается владельцем в настройках GHCR.
# Проверка не использует учетные данные текущего пользователя.
cfg=$(mktemp -d)
trap 'rm -rf "$cfg"' EXIT
for release in v2.0.0 v2.0.1; do
  for platform in linux/amd64 linux/arm64; do
    docker --config "$cfg" pull --platform "$platform" "$IMAGE:$release"
  done
done
