from abc import ABC, abstractmethod
import openai
from google import genai
from google.genai import types

class BaseLLMProvider(ABC):
    @abstractmethod
    def translate(self, text: str, source_lang: str, target_lang: str, custom_instructions: str = "") -> str:
        pass

class OpenAIProvider(BaseLLMProvider):
    def __init__(self, model: str, api_key: str):
        self.model = model
        self.client = openai.OpenAI(api_key=api_key)

    def translate(self, text: str, source_lang: str, target_lang: str, custom_instructions: str = "") -> str:
        prompt = (
            f"You are a professional subtitle translator. "
            f"Translate the following subtitles from {source_lang} to {target_lang}. "
            f"The input contains multiple subtitle blocks separated by blank lines (\\n\\n). "
            f"You must translate the text while strictly preserving the blank line separation "
            f"between each block. Do not add any conversational text or extra formatting.\n\n"
        )
        if custom_instructions:
            prompt += f"Custom Instructions: {custom_instructions}\n\n"
        prompt += f"Input:\n{text}"

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a professional subtitle translator."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3
        )
        return response.choices[0].message.content.strip()

class GeminiProvider(BaseLLMProvider):
    def __init__(self, model: str, api_key: str):
        self.model = model
        self.client = genai.Client(api_key=api_key)

    def translate(self, text: str, source_lang: str, target_lang: str, custom_instructions: str = "") -> str:
        prompt = (
            f"You are a professional subtitle translator. "
            f"Translate the following subtitles from {source_lang} to {target_lang}. "
            f"The input contains multiple subtitle blocks separated by blank lines (\\n\\n). "
            f"You must translate the text while strictly preserving the blank line separation "
            f"between each block. Do not add any conversational text or extra formatting.\n\n"
        )
        if custom_instructions:
            prompt += f"Custom Instructions: {custom_instructions}\n\n"
        prompt += f"Input:\n{text}"

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3
            )
        )
        return response.text.strip()

class DeepseekProvider(OpenAIProvider):
    def __init__(self, model: str, api_key: str):
        self.model = model
        self.client = openai.OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

class LlamaCppProvider(OpenAIProvider):
    def __init__(self, model: str, api_key: str, api_url: str = None):
        self.model = model
        self.client = openai.OpenAI(
            api_key=api_key or "sk-dummy",
            base_url=api_url or "http://localhost:8080/v1"
        )

def get_provider(engine: str, model: str, api_key: str, api_url: str = None) -> BaseLLMProvider:
    if engine.lower() in ["openai", "chatgpt"]:
        return OpenAIProvider(model, api_key)
    elif engine.lower() == "gemini":
        return GeminiProvider(model, api_key)
    elif engine.lower() == "deepseek":
        return DeepseekProvider(model, api_key)
    elif engine.lower() in ["llamacpp", "local"]:
        return LlamaCppProvider(model, api_key, api_url)
    else:
        raise ValueError(f"Unsupported LLM engine: {engine}")
