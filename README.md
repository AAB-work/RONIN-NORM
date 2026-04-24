# RONIN-NORM

Простой сервис и `Open WebUI` pipe для разборa большого нормативного документа с претензиями ЦБ:

- загружает PDF / DOCX / TXT;
- режет документ на отдельные пункты;
- прогоняет пункты через `llm-model` в `vLLM`, чтобы получить нормализованную причину;
- инкрементально раскладывает пункты по кластерам причин;
- на выходе отдает JSON и Markdown-отчет.

## Как устроено

Пайплайн намеренно гибридный:

1. Python пытается стабильно выделить отдельные пункты по нумерации и абзацам.
2. `llm-model` нормализует каждый пункт в короткую формулировку причины.
3. Кластеризация идет инкрементально:
   - сначала быстрый матч по токенам и смысловому отпечатку;
   - потом LLM вызывается только на спорных случаях;
   - в конце выполняется merge очень похожих кластеров.

LLM-контракты в текущей версии сделаны как line-based text protocol, а не как JSON: это устойчивее на длинном контексте и лучше подходит для точечных правок формулировок.

Это лучше подходит под документы, где формулировки почти одинаковые, но номера пунктов и второстепенные детали разные.

## Быстрый старт

```bash
cd /Users/archon/Desktop/Projects/RONIN/RONIN-NORM
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Постоянные настройки backend теперь удобно хранить в корневом `.env`.
В репозитории есть шаблон [`.env.example`](/Users/archon/Desktop/Projects/RONIN/RONIN-NORM/.env.example), а локальный [`.env`](/Users/archon/Desktop/Projects/RONIN/RONIN-NORM/.env) уже добавлен в `.gitignore`, чтобы переменные не приходилось выставлять заново в каждой shell-сессии.

Если `vLLM` уже поднят локально и отдает OpenAI-compatible API на `http://127.0.0.1:8000`, то CLI можно запускать так:

```bash
ronin-norm analyze ./document.pdf --json-out ./results/report.json --md-out ./results/report.md
```

## Запуск сервиса

```bash
ronin-norm serve --host 0.0.0.0 --port 9010
```

Основной endpoint:

- `POST /v1/analyze`
- `POST /v1/analyze-upload`

Пример payload:

```json
{
  "filename": "cb_claims.pdf",
  "text": "..."
}
```

## Подключение к Open WebUI

Файл pipe лежит здесь:

- [openwebui/ronin_norm_pipe.py](/Users/archon/Desktop/Projects/RONIN/RONIN-NORM/openwebui/ronin_norm_pipe.py)

Что делать:

1. В `Open WebUI` открыть `Admin Panel -> Functions`.
2. Импортировать содержимое `openwebui/ronin_norm_pipe.py`.
3. Запустить backend `RONIN-NORM`, например `ronin-norm serve`.
4. В valves функции проверить как минимум:
   - `RONIN_NORM_API_URL` — URL backend-сервиса;
   - `OPENWEBUI_UPLOADS_DIR` — путь до uploads внутри контейнера `Open WebUI`.
   - `PREFER_RAW_UPLOAD=true` — чтобы в backend уходил исходный файл, а не текст, который `Open WebUI` уже извлек из документа.
5. Убедиться, что сервис `RONIN-NORM` доступен по `http://host.docker.internal:9010/v1/analyze`.
6. Выбрать модель `RONIN NORM Cluster`, прикрепить документ и отправить сообщение.

Pipe по умолчанию предпочитает исходный файл из uploads и отправляет его в `RONIN-NORM` через multipart. Если исходный upload недоступен, он fallback'ом использует уже распарсенный текст из `Open WebUI`.
Это снижает влияние встроенного extractor / RAG-обработки `Open WebUI` на результат разбора.
Одного импорта файла pipe недостаточно: без поднятого backend и корректных valves обработка файла не заработает.

## Переменные окружения

- `RONIN_NORM_HOST`
- `RONIN_NORM_PORT`
- `RONIN_NORM_LLM_BASE_URL`
- `RONIN_NORM_LLM_MODEL`
- `RONIN_NORM_LLM_API_KEY`
- `RONIN_NORM_LLM_TIMEOUT`
- `RONIN_NORM_LLM_DISABLE_THINKING`
- `RONIN_NORM_BATCH_SIZE`
- `RONIN_NORM_MAX_ISSUE_CHARS`

Приоритет загрузки такой:

1. Если задан `RONIN_NORM_ENV_FILE`, загружается указанный файл.
2. Иначе читается корневой `.env`.
3. Затем поверх него, если существует, применяется `.env.local`.

## Структура проекта

- [src/ronin_norm/document.py](/Users/archon/Desktop/Projects/RONIN/RONIN-NORM/src/ronin_norm/document.py) — загрузка и разбиение документа.
- [src/ronin_norm/llm.py](/Users/archon/Desktop/Projects/RONIN/RONIN-NORM/src/ronin_norm/llm.py) — клиент к `vLLM`.
- [src/ronin_norm/clustering.py](/Users/archon/Desktop/Projects/RONIN/RONIN-NORM/src/ronin_norm/clustering.py) — инкрементальная кластеризация.
- [src/ronin_norm/pipeline.py](/Users/archon/Desktop/Projects/RONIN/RONIN-NORM/src/ronin_norm/pipeline.py) — orchestration и Markdown-отчет.
- [src/ronin_norm/service.py](/Users/archon/Desktop/Projects/RONIN/RONIN-NORM/src/ronin_norm/service.py) — HTTP API.

## Ограничения текущей версии

- Если OCR у PDF плохой, качество разбиения на пункты сильно падает.
- Сейчас кластеризация ориентирована на русскоязычные документы с нумерованными списками.
- Для нормативных документов разбиение старается выбрать один основной тип нумерации и не резать по одиночным ссылкам и подпунктам, но спорные случаи все равно стоит проверять по warnings.
- Для 700 пунктов это уже рабочий прототип, но на боевом документе почти наверняка захочется докрутить prompt'ы под ваш шаблон претензий.
