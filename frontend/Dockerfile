FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir streamlit==1.40.0 requests==2.32.3

COPY . /app

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
