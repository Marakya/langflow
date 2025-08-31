from langflow.field_typing import Data
from langflow.custom import Component
from langflow.io import MessageTextInput, Output, SecretStrInput
from yandex_cloud_ml_sdk import YCloudML

class YandexGPT(Component):
    display_name = "Yandex GPT"
    description = "LLM от Яндекс"
    documentation: str = "https://cloud.yandex.ru/docs/yandexgpt"
    icon = "custom_components"

    inputs = [
        MessageTextInput(name="input_message", display_name="Input Message"),
        SecretStrInput(name="api_key", display_name="Yandex API Key"),
        SecretStrInput(name="folder_id", display_name="Yandex Folder ID"),
        MessageTextInput(
            name="system_prompt",
            display_name="System Prompt",
            value="Ты — умный и профессиональный ассистент. Отвечай понятно и структурированно."
        ),
        MessageTextInput(
            name="temperature",
            display_name="Temperature",
            value="0.1"
        ),
        MessageTextInput(
            name="max_tokens",
            display_name="Max Tokens",
            value="500"
        ),
    ]

    outputs = [
        Output(display_name="Output", name="output", method="build_output", type="Data"),
    ]

    def build_output(self) -> Data:
        sdk = YCloudML(
            folder_id=self.folder_id,
            auth=self.api_key
        )

        temperature = float(self.temperature)
        max_tokens = int(self.max_tokens)

        messages = [
            {"role": "system", "text": self.system_prompt.strip()},
            {"role": "user", "text": self.input_message.strip()}
        ]

        result = (
            sdk.models.completions("yandexgpt")
            .configure(
                temperature=temperature,
                max_tokens=max_tokens
            )
            .run(messages)
        )

        if result and hasattr(result, 'alternatives') and result.alternatives:
            text_result = result.alternatives[0].text
        else:
            text_result = "Не удалось получить ответ от модели"

        return Data(text=text_result)