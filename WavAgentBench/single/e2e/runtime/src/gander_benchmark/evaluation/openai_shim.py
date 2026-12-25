"""Private evaluator-only OpenAI client transport for unchanged native scripts.

Installed as openai.py only during native acceptance, after task actors stop.
Supports the exact chat.completions.create surface used by SWE-Interact's
original rubric evaluator. Credentials remain in this one exec's environment.
"""
import json
import os
from types import SimpleNamespace
import urllib.request


class OpenAI:
    def __init__(self, api_key=None, base_url=None, **kwargs):
        self.api_key = api_key or os.environ["EVAL_API_KEY"]
        self.base_url = (base_url or os.environ["EVAL_BASE_URL"]).rstrip("/")
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, *, model, messages, **kwargs):
        if os.environ.get("GANDER_NATIVE_TRANSPORT", "dashscope") == "dashscope":
            endpoint = self.base_url + "/services/aigc/multimodal-generation/generation"
            payload = {"model": model, "input": {"messages": messages},
                "parameters": {"result_format": "message", "temperature": 0,
                    "top_p": 0.01, "top_k": 0, "enable_search": False,
                    "enable_thinking": False, **kwargs}}
        else:
            endpoint = self.base_url + "/chat/completions"
            payload = {"model": model, "messages": messages, **kwargs}
        request = urllib.request.Request(endpoint, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key})
        with urllib.request.urlopen(request, timeout=240) as response:
            value = json.load(response)
        choice = value.get("output", value)["choices"][0]
        if choice.get("finish_reason") not in {None, "stop"}:
            raise ValueError("Native rubric judge response was incomplete")
        message = dict(choice["message"])
        if isinstance(message.get("content"), list):
            message["content"] = "\n".join(part["text"] for part in message["content"] if "text" in part)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(**message))])
