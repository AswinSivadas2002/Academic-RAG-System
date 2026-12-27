from langfuse.openai import OpenAI

from app.config import settings

client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)


def ask_llm(system: str, user: str) -> str:
    options = {}
    if settings.llm_temperature is not None:
        options["temperature"] = settings.llm_temperature

    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_completion_tokens=2048,
        **options,
    )
    return response.choices[0].message.content or ""