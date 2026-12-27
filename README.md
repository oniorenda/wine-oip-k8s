# wine-oip-k8s

Сервис классификации вин (логистическая регрессия, ONNX) по контракту
[Open Inference Protocol](https://github.com/kserve/open-inference-protocol) (REST, v2)
и его развертывание в Kubernetes. Сам сервис сделан в
[wine-oip-service](https://github.com/oniorenda/wine-oip-service), здесь он доработан для кластера.

- Модель: `wine`, версии `1` и `2`
- Порт: `8080`
- Образы: `ghcr.io/oniorenda/wine-oip-k8s:v1` и `:v2` (linux/amd64, linux/arm64)
- Манифесты: папка `k8s/`, описание ниже

## Данные и модель

Датасет Wine из scikit-learn: 178 вин трех сортов винограда, 13 химических показателей.
Модель: StandardScaler + LogisticRegression, экспорт в ONNX, инференс через `onnx.reference`.
Обучение: `python train.py <версия>`, артефакты лежат в `artifacts/<версия>/`.

| Версия | Регуляризация | Accuracy на тесте |
|---|---|---|
| `1` | `alpha=1` | 0.9722 |
| `2` | `alpha=10` | 1.0 |

Разбиение одно и то же (`split_seed=42`), тест из 36 вин. Вторая модель сильнее
регуляризована, поэтому ее вероятности мягче, чем у первой.

## Сигнатура

| | name | datatype | shape |
|---|---|---|---|
| вход | `input` | FP32 | `[-1, 13]` |
| выход | `probabilities` | FP32 | `[-1, 3]` |
| выход | `label` | INT64 | `[-1]` |

Порядок признаков: alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols,
flavanoids, nonflavanoid_phenols, proanthocyanins, color_intensity, hue,
od280/od315_of_diluted_wines, proline.
Классы: 0, 1, 2 (сорт винограда). Максимальный батч 1024.

## Эндпоинты

- `GET /v2/health/live`, `GET /v2/health/ready`
- `GET /v2`
- `GET /v2/models/wine`, `GET /v2/models/wine/versions/1`
- `GET /v2/models/wine/ready`, `GET /v2/models/wine/versions/1/ready`
- `POST /v2/models/wine/infer`, `POST /v2/models/wine/versions/1/infer`

Ошибки возвращаются как `{"error": "..."}`: 400 неверный запрос, 404 нет модели/пути
или нет `wine_id` в базе признаков, 405 не тот метод, 413 слишком большое тело,
503 занят слот инференса или недоступна база признаков.

## Запуск

Модель не входит в образ: сервис читает ее из `MODEL_PATH/MODEL_VERSION`
(в образе `/models/wine/1` или `/models/wine/2`). Локально папку можно примонтировать:

```bash
docker run --rm -p 8080:8080 -v "$PWD/artifacts:/models/wine:ro" ghcr.io/oniorenda/wine-oip-k8s:v1

curl -X POST http://localhost:8080/v2/models/wine/infer \
  -H "content-type: application/json" \
  -d '{"inputs":[{"name":"input","shape":[1,13],"datatype":"FP32","data":[14.23,1.71,2.43,15.6,127,2.8,3.06,0.28,2.29,5.64,1.04,3.92,1065]}]}'
```

## Разработка

```bash
uv sync
uv run python train.py 1
uv run python train.py 2
uv run pytest
uv run uvicorn app:app --port 8080
uv run schemathesis run http://localhost:8080/openapi.json --checks all
uv run python fuzz_signature.py http://localhost:8080 wine 2000
```

## Переменные окружения

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `MODEL_PATH` | `/models/wine` | папка с версиями модели, в каждой `model.onnx` и `metadata.json` |
| `MODEL_NAME` | из `metadata.json` | имя модели в метаданных и в пути `/v2/models/{name}` |
| `MODEL_VERSION` | задается в образе | какую версию из `MODEL_PATH` загрузить |
| `SERVICE_VERSION` | задается в образе | версия сервера в `GET /v2` |
| `WORKERS` | `4` | число процессов uvicorn |
| `REDIS_HOST`, `REDIS_PORT`, `REDIS_PASSWORD` | не заданы, `6379` | база признаков; без `REDIS_HOST` она выключена |
| `FEATURE_KEY_PREFIX` | `wine:` | префикс ключей в базе |

## База признаков

Если задан `REDIS_HOST`, вместо признаков можно передать идентификаторы вин:
вход `wine_id` (BYTES, shape `[N]`). Сервис берет из Redis ключи `wine:<wine_id>`
со строками из 13 признаков через запятую в том же порядке и отвечает так же, как на вход
`input`. Это шаг предобработки перед моделью (как transformer в KServe), поэтому в
метаданных модели остается ее собственная сигнатура с одним входом `input`. Нет ключа - 404,
база недоступна или неверный пароль - 503.

## Kubernetes

Манифесты лежат в `k8s/`:

| Файл | Объект | Что делает |
|---|---|---|
| `configmap.yaml` | ConfigMap `inference-config` | `MODEL_NAME`, `MODEL_PATH`, `WORKERS`, адрес базы признаков |
| `secret.yaml` | Secret `inference-db` | пароль тестовой базы признаков |
| `pvc.yaml` | PVC `inference-data` | том для файлов модели |
| `job.yaml` | Job `model-download` | скачивает обе версии модели с GitHub на том и сверяет SHA256 |
| `deployment.yaml` | Deployment `inference` | 2 реплики, образ с фиксированной версией, requests и limits, пробы, том модели в режиме readOnly |
| `service.yaml` | Service `inference` | ClusterIP, порт 8080 |
| `hpa.yaml` | HPA `inference` | от 2 до 3 реплик по CPU (50% от requests) |
| `feature-db.yaml` | Deployment и Service `feature-db` | тестовый Redis с тремя винами, пароль из `inference-db` |

На томе модели лежат так: `/models/wine/1/` и `/models/wine/2/`.
Реплика сначала ждет в init-контейнере, пока Job положит модель на том, затем сервис
загружает модель в lifespan, проверяет SHA256 и делает прогрев. До этого HTTP не
отвечает, поэтому readinessProbe (`/v2/health/ready`) не проходит, и трафик на реплику
не идет. livenessProbe (`/v2/health/live`) перезапускает зависший процесс.
В образе по умолчанию 4 процесса uvicorn, как в ДЗ 1, но в кластере WORKERS=1. Так один Pod использует примерно столько CPU, сколько у него в requests, и HPA правильно видит загрузку.

### Подготовка кластера

Проверялось на Kubernetes из Docker Desktop (один узел, storageclass `hostpath`).
Для HPA нужен metrics-server:

```bash
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl patch deployment metrics-server -n kube-system --type=json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
kubectl top nodes
```

### Развертывание

```bash
kubectl apply -f k8s/
kubectl wait --for=condition=complete job/model-download --timeout=180s
kubectl rollout status deployment/inference
kubectl get pods -l app=inference
```

### Запросы

Изнутри кластера, из отдельного Pod, по DNS-имени сервиса:

```bash
kubectl run curl-test --rm -it --restart=Never --image=curlimages/curl:8.11.1 -- \
  curl -s http://inference.default.svc.cluster.local:8080/v2/models/wine
```

Снаружи через port-forward:

```bash
kubectl port-forward service/inference 8090:8080
curl http://localhost:8090/v2/models/wine
curl -X POST http://localhost:8090/v2/models/wine/infer -H "content-type: application/json" -d @examples/infer_request.json
curl -X POST http://localhost:8090/v2/models/wine/infer -H "content-type: application/json" -d @examples/infer_from_db.json
```

Ответ на `examples/infer_from_db.json` зависит от признаков вина `1` в базе. Если записать
туда признаки вина третьего сорта, `label` сменится с `0` на `2`:

```bash
kubectl exec deployment/feature-db -- sh -c 'redis-cli -a "$REDIS_PASSWORD" --no-auth-warning SET wine:1 12.86,1.35,2.32,18.0,122.0,1.51,1.25,0.21,0.94,4.1,0.76,1.29,630.0'
```

### Смена имени модели

```bash
kubectl patch configmap inference-config --type merge -p '{"data":{"MODEL_NAME":"wine-v2"}}'
kubectl rollout restart deployment/inference
kubectl rollout status deployment/inference
curl http://localhost:8090/v2/models/wine-v2
```

Реплики после перезапуска берут модель с того же тома, Job второй раз не запускается.

### Обновление и откат

| Образ | `SERVICE_VERSION` | `MODEL_VERSION` |
|---|---|---|
| `v1` | `1` | `1` |
| `v2` | `2` | `2` |

Обе версии модели уже лежат на томе, поэтому новый образ просто загружает другую папку.

```bash
kubectl set image deployment/inference inference=ghcr.io/oniorenda/wine-oip-k8s:v2
kubectl rollout status deployment/inference
curl http://localhost:8090/v2/models/wine
kubectl rollout undo deployment/inference
kubectl rollout status deployment/inference
curl http://localhost:8090/v2/models/wine
```

После обновления в метаданных `"versions": ["2"]` и другие вероятности в ответе
на `examples/infer_request.json`, после отката снова `["1"]`.

### Автомасштабирование

```bash
kubectl get hpa inference --watch
```

Под нагрузкой (например, `loadtest/locustfile.py` через port-forward) средняя загрузка CPU
превышает 50% от requests, и HPA поднимает третью реплику. После снятия нагрузки он
через минуту стабилизации возвращается к двум репликам.

### Удаление

```bash
kubectl delete -f k8s/
```

## CI/CD

`.github/workflows/ci.yml`: тесты -> сборка образа -> smoke-тест и фаззинг контейнера ->
сборка под linux/amd64 и linux/arm64 -> push в GHCR -> SBOM в артефактах запуска.
Теги образа: `sha-<коммит>` для каждого коммита в `main` и имя git-тега (`v1`, `v2`) для тегов.
