from langflow.custom import Component
from langflow.io import MessageTextInput, Output, SecretStrInput, DropdownInput
from langchain_community.llms import GigaChat
from langflow.schema import Data


class GChat(Component):
    display_name = "GigaChat"
    description = "LLM from Sber."
    documentation: str = "http://docs.langflow.org/components/custom"
    icon = "custom_components"

    model_list = ['GigaChat-2', 'GigaChat-2-Pro', 'GigaChat-2-Max']
    scope_list = ['GIGACHAT_API_PERS', 'GIGACHAT_API_CORP', 'GIGACHAT_API_B2B']

    inputs = [
        MessageTextInput(name="input_message", display_name="Input Message"),
        SecretStrInput(name="giga_api", display_name="GigaChat API Key"),
        DropdownInput(name="model_name", display_name="Model", options=model_list),
        DropdownInput(name="scope", display_name="Scope", options=scope_list, value="GIGACHAT_API_PERS"),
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
        # конвертируем числовые параметры
        temperature = float(self.temperature)
        max_tokens = int(self.max_tokens)

        # инициализация модели
        llm = GigaChat(
            verify_ssl_certs=False,
            model=self.model_name,
            credentials=self.giga_api,
            scope=self.scope,
            temperature=temperature,
            max_tokens=max_tokens
        )

        # формируем полный текст запроса с системным промптом
        prompt = f"{self.system_prompt}\n\n{self.input_message}"

        # получение ответа
        data = llm.invoke(prompt)
        return Data(text=str(data))