
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements-deployment.txt .

RUN python -m pip install --no-cache-dir -r requirements-deployment.txt

COPY deployment/app.py deployment/app.py
COPY deployment/category_map.json deployment/category_map.json
COPY models/random_forest_v2.joblib models/random_forest_v2.joblib

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "deployment.app:app", "--host", "0.0.0.0", "--port", "8000"]
