FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bot.py composer.py contexts.py conversation_handlers.py llm_client.py store.py validator.py ui.py ./
COPY expanded ./expanded
COPY submission.jsonl ./

ENV PORT=8080
EXPOSE 8080

CMD ["sh", "-c", "uvicorn bot:app --host 0.0.0.0 --port ${PORT}"]
