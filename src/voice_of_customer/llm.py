"""Conversa com o modelo de linguagem por uma API no formato da OpenAI.

O padrão é o Ollama local. Para usar outro serviço, basta mudar as variáveis de ambiente
VOC_LLM_URL, VOC_LLM_MODEL e VOC_LLM_KEY.
"""

import json
import os
from dataclasses import dataclass

import httpx

DEFAULT_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL = "qwen3.5:9b"


class ModelError(RuntimeError):
    """O modelo de linguagem não respondeu ou respondeu algo que não dá para usar."""


class InvalidAnswer(ModelError):
    """Veio uma resposta, mas cortada ou fora do formato."""


@dataclass
class ChatModel:
    model: str = ""
    url: str = ""
    key: str = ""
    timeout: float = 300

    def ask(self, system: str, user: str, schema: dict | None = None, max_tokens: int = 800) -> str:
        url = self.url or os.getenv("VOC_LLM_URL", DEFAULT_URL)
        key = self.key or os.getenv("VOC_LLM_KEY", "")
        body = {
            "model": self.model or os.getenv("VOC_LLM_MODEL", DEFAULT_MODEL),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "seed": 42,
            "max_tokens": max_tokens,
        }
        if ":11434" in url:
            body["reasoning_effort"] = "none"  # sem isso, o modelo pensa em voz alta antes
        if schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema, "strict": True},
            }
        try:
            response = httpx.post(
                f"{url.rstrip('/')}/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {key}"} if key else {},
                timeout=self.timeout,
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise ModelError(
                f"O modelo de linguagem não respondeu em {url}. Veja se o Ollama está aberto e se "
                f"o modelo {body['model']} foi baixado."
            ) from error
        return (response.json()["choices"][0]["message"]["content"] or "").strip()

    def ask_json(self, system: str, user: str, schema: dict, max_tokens: int) -> dict:
        text = self.ask(system, user, schema, max_tokens)
        try:
            answer = json.loads(text)
        except json.JSONDecodeError as error:
            raise InvalidAnswer("O modelo devolveu uma resposta cortada. Tente de novo.") from error
        if not isinstance(answer, dict) or not set(schema.get("required", ())) <= answer.keys():
            raise InvalidAnswer("O modelo devolveu uma resposta fora do formato. Tente de novo.")
        return answer
