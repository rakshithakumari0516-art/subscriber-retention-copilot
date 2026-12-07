
import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3

def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the supplied offline mock LLM, or the live API when explicitly enabled."""

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"

    if live_mode:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is missing.")

        url = mock_llm.URL
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        post_function = requests.post
    else:
        url = mock_llm.URL
        headers = {
            "Authorization": "Bearer mock-token",
            "Content-Type": "application/json"
        }
        post_function = mock_llm.post

    for attempt in range(MAX_RETRIES + 1):
        response = post_function(
            url,
            headers=headers,
            json=payload
        )

        if response.status_code == 200:
            data = response.json()
            choice = data["choices"][0]

            if choice.get("finish_reason") == "length":
                print("Note: LLM response may be incomplete (token limit reached).")

            return choice["message"]["content"].strip()

        if response.status_code == 429 and attempt < MAX_RETRIES:
            time.sleep(BASE_DELAY * (2 ** attempt))
            continue

        raise RuntimeError(
            f"LLM request failed: HTTP {response.status_code}. "
            f"Response: {response.text[:300]}"
        )

    raise RuntimeError("LLM request failed after retries.")
