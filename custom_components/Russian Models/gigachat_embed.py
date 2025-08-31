from langchain_gigachat.embeddings import GigaChatEmbeddings
from pydantic.v1 import SecretStr

from langflow.base.models.model import LCModelComponent
from langflow.field_typing import Embeddings
from langflow.io import DropdownInput, IntInput, MessageTextInput, Output, SecretStrInput, BoolInput


class GigaChatEmbeddingsComponent(LCModelComponent):
    display_name = "GigaChat Embeddings"
    description = "Generate embeddings using GigaChat models."
    name = "GigaChatEmbeddings"

    inputs = [
        SecretStrInput(
            name="credentials",
            display_name="GigaChat API Key",
            required=True
        ),
        BoolInput(
            name="verify_ssl_certs",
            display_name="Verify SSL Certificates",
            advanced=True,
            value=True
        ),
        IntInput(
            name="max_concurrent_requests",
            display_name="Max Concurrent Requests",
            advanced=True,
            value=64
        ),
        IntInput(
            name="max_retries",
            display_name="Max Retries",
            advanced=True,
            value=5
        ),
        IntInput(
            name="timeout",
            display_name="Request Timeout",
            advanced=True,
            value=120
        ),
    ]

    outputs = [
        Output(display_name="Embeddings", name="embeddings", method="build_embeddings"),
    ]

    def build_embeddings(self) -> Embeddings:
        if not self.credentials:
            raise ValueError("GigaChat API Key is required")

        api_key = SecretStr(self.credentials).get_secret_value()

        return GigaChatEmbeddings(
            credentials=api_key,
            verify_ssl_certs=False
        )