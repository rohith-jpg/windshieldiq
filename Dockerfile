FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt requirements-postgres.txt ./
RUN pip install --no-cache-dir -r requirements-postgres.txt
COPY . .
EXPOSE 8501
# The app builds the database and analytics on first launch (SQLite by default,
# PostgreSQL when DATABASE_URL is set, as in docker-compose.yml).
CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
