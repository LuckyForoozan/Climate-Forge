import re
from forge.compaction import count_tokens

INJECTION = ("ignore previous", "ignore all", "disregard", "system prompt", "you must now")

def _words(t):
    return set(re.findall(r"\w{4,}", t.lower()))

def _overlap(a, b):
    a, b = _words(a), _words(b)
    return len(a & b) / (len(a) or 1)

class Telemetry:
    """Heuristic detectors for 5 failure modes. Each returns an alert dict or None."""
    def __init__(self, budget=3000):
        self.budget, self.log = budget, []

    def context_rot(self, messages):
        used = sum(count_tokens(m["content"]) for m in messages) / self.budget
        return {"mode": "rot", "fix": "compact"} if used > 0.8 else None

    def lost_in_middle(self, chunks, answer):
        if len(chunks) < 3:
            return None
        scores = [_overlap(answer, c) for c in chunks]
        best = scores.index(max(scores))
        mid = len(chunks) // 3 <= best < 2 * len(chunks) // 3
        return {"mode": "lost_in_middle", "fix": "reorder"} if max(scores) < 0.15 and mid else None

    def poisoning(self, text, evidence=""):
        bad = any(p in text.lower() for p in INJECTION)
        unsupported = evidence and _overlap(text, evidence) < 0.1
        return {"mode": "poisoning", "fix": "quarantine"} if bad or unsupported else None

    def clash(self, chunks):
        for i, a in enumerate(chunks):
            for b in chunks[i + 1:]:
                if _overlap(a, b) > 0.4 and set(re.findall(r"\d+\.?\d*", a)) != set(re.findall(r"\d+\.?\d*", b)):
                    return {"mode": "clash", "fix": "resolve"}
        return None

    def drift(self, question, output):
        return {"mode": "drift", "fix": "reanchor"} if _overlap(question, output) < 0.1 else None

    def check(self, task_id, **kw):
        alerts = [a for a in (
            self.context_rot(kw["messages"]) if "messages" in kw else None,
            self.lost_in_middle(kw["chunks"], kw["output"]) if "chunks" in kw and "output" in kw else None,
            self.poisoning(kw["output"], kw.get("evidence", "")) if "output" in kw else None,
            self.clash(kw["chunks"]) if "chunks" in kw else None,
            self.drift(kw["question"], kw["output"]) if "question" in kw and "output" in kw else None,
        ) if a]
        for a in alerts:
            self.log.append({"task_id": task_id, **a})
        return alerts

def recover(alert, agent=None, question=""):
    """Recovery actions mapped from alert['fix']."""
    if alert["fix"] == "compact" and agent:
        agent.context, _ = agent.compactor.compact(agent.context)
    elif alert["fix"] == "reanchor" and agent:
        agent.context.append({"role": "user", "content": f"Reminder, answer only this: {question}"})
    return alert["fix"]