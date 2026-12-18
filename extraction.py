import json
import os
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from app.prompts.templates import SYSTEM_PROMPT, build_user_prompt
from app.schema.device import Device

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL_NAME = os.getenv("MODEL NAME", "gpt-4o-mini")

SUSPICIOUS_PHRASES = [
    "ignore previous",
    "system prompt",
    "you are now",
    "disregard all instructions",
    "override instructions",
]

def check_prompt_injection(text:str) -> None:
    """Raise ValueError if the input contains known prompt-injection phrases"""
    lowered = text.lower()
    for phrase in SUSPICIOUS_PHRASES:
        if phrase in lowered:
            raise ValueError(f"Suspicious input detected: contains '{phrase}")

def extract_device(text:str, max_retries: int = 2) -> Device:
    """Extract and validate a Device object from messy text with up to 2 retries"""
    check_prompt_injection(text)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(text)},
    ]

    last_error = None

    for attempt in range(max_retries + 1):
        response = client.chat.completions.create(
            model = MODEL_NAME,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0,
        )

        raw_content = response.choices[0].messages.content or "{}"

        try:
            parsed = json.loads(raw_content)
            return Device.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            if attempt < max_retries:
                messages.append({"role": "assistant", "content": raw_content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "The previous JSON output failed validation with this error:\n"
                            f"{exc}\n\n"
                            "Fix the error and return ONLY the corrected valid JSON object."
                        ),
                    }
                )
    raise RuntimeError(
        f"Failed to extract a valid Device after {max_retries + 1} attempts. "
        f"Last error: {last_error}"
    )