import json, time
from pathlib import Path

def _score(query, text):
    q, t = set(query.lower().split()), set(text.lower().split())
    return len(q & t) / (len(q) or 1)

class _Store:
    def __init__(self, path):
        self.path = Path(path)
        self.items = json.loads(self.path.read_text()) if self.path.exists() else []

    def _save(self):
        self.path.write_text(json.dumps(self.items, indent=2))

    def search(self, query, k=2, min_score=0.2):
        ranked = sorted(self.items, key=lambda x: _score(query, x["text"]), reverse=True)
        return [x for x in ranked[:k] if _score(query, x["text"]) >= min_score]

class EpisodicMemory(_Store):
    """Past runs. Write policy: only finished runs."""
    def write(self, task_id, question, answer, correct):
        self.items.append({"t": time.time(), "task_id": task_id, "text": question,
                           "answer": answer, "correct": correct})
        self._save()

class SemanticMemory(_Store):
    """Facts. Write policy: confidence >= threshold and no duplicates."""
    def write(self, fact, source, confidence, threshold=0.7):
        if confidence < threshold or any(x["text"] == fact for x in self.items):
            return False
        self.items.append({"t": time.time(), "text": fact, "source": source,
                           "confidence": confidence})
        self._save()
        return True
    