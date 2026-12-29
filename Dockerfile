# One image for the API, the workers, the scheduler and the interface. The command decides which it is.
FROM python:3.13-slim AS build
COPY pyproject.toml README.md LICENSE /app/
COPY src /app/src
COPY server/automl_server /app/server/automl_server
RUN python -m venv /venv && /venv/bin/pip install --no-cache-dir "/app[server,ui]"

FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app && install -d -o app /data
COPY --from=build /venv /venv
COPY server/ui /app/ui
COPY .streamlit /app/.streamlit
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
USER app
EXPOSE 8000
CMD ["uvicorn", "automl_server.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
