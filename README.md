# MLOps ДЗ1 — MNIST serving

Локальный FastAPI-сервис для исходного `mnist-1.onnx`, HTTP/JSON Open Inference Protocol V2.
Python 3.12. Модель включена в проект, скачивание при запуске не требуется.

## Запуск

Из папки проекта:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --host 127.0.0.1 --port 8080
```

На текущем Mac окружение `.venv` уже создано; достаточно последней команды
с `.venv/bin/uvicorn` вместо `uvicorn`.

Документация: http://127.0.0.1:8080/docs

```bash
.venv/bin/python scripts/smoke.py
.venv/bin/python -m pytest -q
```

## Контракт

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/v2` | Сведения о сервере |
| GET | `/v2/health/live` | Сервер работает |
| GET | `/v2/health/ready` | Модель загружена и прогрета |
| GET | `/v2/models/mnist` | Сигнатура модели |
| GET | `/v2/models/mnist/ready` | Готовность модели |
| POST | `/v2/models/mnist/infer` | Предсказание |

Модель поддерживает также `/v2/models/mnist/versions/1` и его `/ready`, `/infer`.
Неизвестная модель/версия: 404. Неверный запрос: 400. Слишком большой запрос: 413.
Ошибки возвращаются как `{"error": "описание"}`. Readiness до загрузки: 503;
ошибка загрузки останавливает запуск сервиса.

Вход: `Input73`, FP32, `[1,1,28,28]`, плоский массив 784 чисел в порядке строк.
Выход: `Plus422_Output_0`, FP32, `[1,10]`, десять оценок классов 0–9 (не вероятности).
Для выбора цифры берут индекс максимальной оценки. Ожидаемый масштаб пикселей 0–255:
деление на 255 уже находится внутри графа. Пустое изображение из smoke-теста
проверяет работоспособность, а не качество распознавания.

```python
import json
from urllib.request import Request, urlopen
payload = {
    'id': 'example',
    'inputs': [{'name': 'Input73', 'datatype': 'FP32',
                'shape': [1, 1, 28, 28], 'data': [0.0] * 784}],
}
request = Request('http://127.0.0.1:8080/v2/models/mnist/infer',
                  data=json.dumps(payload).encode(),
                  headers={'Content-Type': 'application/json'})
print(json.load(urlopen(request)))
```

Проверяются имя, datatype, точная форма, количество элементов, тип чисел и
конечность FP32. Булевы значения, строки, NaN/Infinity отклоняются.
Лимит тела запроса — 64 KiB, включая потоковую передачу. Поддержаны `id` и выбор
выхода через `outputs`; параметры расширений отклоняются, `extensions: []`.
Это минимальный HTTP/JSON профиль для одной модели; gRPC и binary extensions отсутствуют.

## Исходная модель и совместимость

Источник: https://huggingface.co/onnxmodelzoo/mnist-1
Использован файл из вложения пользователя, 27 266 байт, без изменения:
SHA256 `22239f3fcc38f34d02eecd6869aed15b93f8e3e1125dda48990d244a5e113d49`.

У файла opset 1. `onnx.reference.ReferenceEvaluator` запускает граф;
`app/model.py` дополняет старую семантику Reshape (форма в атрибуте), Add и Div
(broadcast/axis). Это необходимо: современный evaluator не реализует Reshape-1,
а обычное NumPy broadcasting не эквивалентно старому `axis=1`.
Веса и граф не переписываются. Эти операции отдельно покрыты тестами.
Модель прогревается при старте; обращения к evaluator защищены блокировкой.

Прямые runtime-зависимости: FastAPI, Uvicorn, ONNX и NumPy; NumPy также является
обязательной зависимостью ONNX. Остальные строки requirements фиксируют транзитивные
зависимости. ONNX Runtime, PyTorch и sklearn не используются. Если список разрешённых
зависимостей в проверке SBOM буквальный, преподавателю нужно подтвердить допустимость
транзитивных зависимостей ONNX/FastAPI. Тестовые пакеты в контейнер не включаются.

## Docker

```bash
docker build -t mlops-hw1:local .
docker run --rm --name mnist -p 8081:8080 --cpus=4 --memory=16g mlops-hw1:local
.venv/bin/python scripts/smoke.py http://127.0.0.1:8081
```

Образ запускается от непривилегированного пользователя. Внутренний порт 8080,
есть HEALTHCHECK. `MODEL_PATH` позволяет указать другой путь к тому же артефакту.

## GitHub Actions и поставка

Загрузить **содержимое этой папки в корень отдельного GitHub-репозитория** с веткой main.
`.github/workflows/ci.yml` выполняет:

1. Установку зафиксированных зависимостей и pytest.
2. Сборку образа Linux, проверку размера менее 1 GB и HTTP inference в контейнере.
3. На main и тегах v* — публикацию именно проверенного образа в
   `ghcr.io/<owner>/<repository>` через встроенный `GITHUB_TOKEN`.
   Теги: `sha-<полный commit SHA>`, `latest` для main, версия для v*.
   Pull request запускает проверки без публикации.

После первой публикации открыть настройки пакета GHCR и сделать его Public;
отдельно проверить `docker pull` без авторизации. Публикация пакета не означает
автоматически публичный доступ. Основа CI/CD подготовлена локально; успешный запуск
GitHub Actions и доступность registry подтверждаются после загрузки репозитория.
Kubernetes/deploy на внешний сервер и нагрузочный отчёт на дополнительный балл не включены.

## Источники

- [Open Inference Protocol](https://github.com/kserve/open-inference-protocol/blob/main/specification/protocol/inference_rest.md)
- [KServe V2](https://kserve.github.io/website/docs/concepts/architecture/data-plane/v2-protocol)
- [ONNX reference evaluator](https://onnx.ai/onnx/api/reference.html)
- [Reshape](https://onnx.ai/onnx/operators/onnx__Reshape.html), [Add](https://onnx.ai/onnx/operators/onnx__Add.html)
