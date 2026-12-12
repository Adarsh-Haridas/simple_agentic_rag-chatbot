FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# installed before the code is copied, so a code change does not reinstall everything
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py backend.py ./

# run as a normal user that can only write to the data folder
RUN useradd --create-home appuser \
    && mkdir /app/data \
    && chown appuser /app/data
USER appuser

# the app uses relative paths, so chatbot.db, chroma_db and uploads are all created here
WORKDIR /app/data

EXPOSE 8501

CMD ["streamlit", "run", "/app/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
