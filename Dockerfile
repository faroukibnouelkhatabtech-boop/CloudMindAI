FROM python:3.11-slim AS base
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1

FROM base AS benchmark-api
COPY requirements_api.txt .
RUN pip install --no-cache-dir -r requirements_api.txt
COPY cloudmind /app/cloudmind
COPY public_results /app/public_results
EXPOSE 8766
CMD ["python","-m","uvicorn","cloudmind.public_api:app","--host","0.0.0.0","--port","8766"]

FROM base AS dashboard
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY dashboard.py PUBLIC_DEMO ./
COPY .streamlit /app/.streamlit
COPY reference_results /app/reference_results
COPY public_results /app/public_results
ENV CLOUDMIND_MODE=replay
EXPOSE 8501
CMD ["python","-m","streamlit","run","dashboard.py","--server.address","0.0.0.0","--server.port","8501","--server.headless","true"]
