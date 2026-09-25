# Проверка 25 сентября 2026

- Исходный файл совпадает с вложением по SHA256, файл модели не изменён.
- Python 3.12: 27 тестов прошли; в том числе реальные предсказания,
  валидация, версии, readiness, параллельные запросы, 20 случайных тензоров,
  битый и глубоко вложенный JSON, ограничение размера, старые ONNX-операции.
- `pip check`: конфликтов зависимостей нет.
- Реальный Uvicorn HTTP-запуск: metadata, readiness и inference успешно проверены.
- Docker-образ `mlops-hw1:local` собран на этом Mac, платформа linux/arm64.
- `docker image inspect` сообщает Size = 78 535 882 байт (< 1 GB).
- Контейнер запущен с лимитами 4 CPU / 16 GiB, пользователь uid=10001.
- HTTP smoke-тест контейнера на 127.0.0.1:8081 успешен: id сохранён,
  выход FP32 [1,10], 10 конечных оценок. Результат совпадает с запуском вне Docker.
- GitHub Actions подготовлен, но не запускался: remote-репозиторий не подключён.
  Linux/amd64 проверится в GitHub Actions на ubuntu-latest.
- Публичная публикация в GHCR пока не выполнена.
- Точность распознавания на размеченном MNIST и нагрузочный тест не измерялись.
- Есть предупреждение Starlette о будущем переходе TestClient с httpx на httpx2;
  текущие зафиксированные зависимости проходят тесты.

На Mac обнаружена старая ссылка `/usr/local/bin/docker` на Docker.app на Desktop.
Системная ссылка не изменялась. Рабочие исполняемые файлы:
`/Applications/Docker.app/Contents/Resources/bin/docker` и
`/Applications/Docker.app/Contents/Resources/cli-plugins/docker-buildx`.

Контейнер `mlops-hw1-check` оставлен работающим на http://127.0.0.1:8081/docs.
Остановка:

```bash
/Applications/Docker.app/Contents/Resources/bin/docker stop mlops-hw1-check
```
