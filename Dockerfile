# FROM langflowai/langflow:latest
FROM langflowai/langflow:1.5.0.post2

RUN python3 -m ensurepip

RUN python3 -m pip install --no-cache-dir gigachat yandex-cloud-ml-sdk langchain langchain-core langchain-community langchain_gigachat

WORKDIR /app

ENV LANGFLOW_COMPONENTS_PATH=/app/custom_components/
ENV LANGFLOW_CONFIG_DIR=/app

# Копируем env и компоненты
COPY .env .env
COPY custom_components /app/custom_components/

EXPOSE 80

# Запуск Langflow
CMD ["langflow", "run", "--env-file", ".env", "--components-path", "/app/custom_components/", "--host", "0.0.0.0", "--port", "80"]

