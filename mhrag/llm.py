"""Minimal OpenAI-compatible chat client (works with vLLM, DashScope, OpenAI)."""
import os
import time

from openai import OpenAI


class ChatLLM:
    def __init__(self, model, base_url=None, api_key=None, max_tokens=512, timeout=120):
        self.model = model
        self.max_tokens = max_tokens
        self.client = OpenAI(base_url=base_url, api_key=api_key or os.getenv("OPENAI_API_KEY", "EMPTY"), timeout=timeout)
        self.calls = 0

    def chat(self, messages, stop=None, max_tokens=None, temperature=0.0, retries=3):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        for attempt in range(retries):
            try:
                r = self.client.chat.completions.create(model=self.model, messages=messages, temperature=temperature,
                                                        max_tokens=max_tokens or self.max_tokens, stop=stop)
                self.calls += 1
                return r.choices[0].message.content or ""
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(3 * (attempt + 1))
