def count_tokens(text):
    return int(len(text.split()) * 1.3)   # rough estimate, swap for tiktoken later

class ContextCompactor:
    """When history exceeds the token budget, summarize the oldest messages and keep the recent ones."""
    def __init__(self, budget=3000, keep_recent=4, summarizer=None):
        self.budget, self.keep_recent = budget, keep_recent
        self.summarizer = summarizer or self._prune   # pass an LLM function: summarizer(text) -> str

    @staticmethod
    def _prune(text):
        return text[:500] + " ...[pruned]"

    def total(self, messages):
        return sum(count_tokens(m["content"]) for m in messages)

    def compact(self, messages):
        if self.total(messages) <= self.budget or len(messages) <= self.keep_recent:
            return messages, False
        old, recent = messages[:-self.keep_recent], messages[-self.keep_recent:]
        summary = self.summarizer("\n".join(f'{m["role"]}: {m["content"]}' for m in old))
        return [{"role": "system", "content": f"Summary of earlier steps: {summary}"}] + recent, True