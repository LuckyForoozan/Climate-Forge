import os, time
from groq import Groq, RateLimitError
from dotenv import load_dotenv

load_dotenv()

_clients = [Groq(api_key=os.environ[f"GROQ_API_KEY{i}"]) for i in range(1, 5)]
_cur = 0

def llm(system, messages, model="openai/gpt-oss-120b"):
    global _cur
    for attempt in range(8):
        try:
            r = _clients[_cur].chat.completions.create(
                model=model, temperature=0,
                messages=[{"role": "system", "content": system}] + messages)
            return r.choices[0].message.content
        except RateLimitError:
            _cur = (_cur + 1) % len(_clients)
            time.sleep(2)
    raise RuntimeError("Rate limit: retries exhausted")