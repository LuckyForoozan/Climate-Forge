from forge.compaction import count_tokens
from forge.telemetry import Telemetry

class BaselinePipeline:
    """Naive RAG: retrieve top-k chunks, ask the LLM once."""
    def __init__(self, llm, index, k=2):
        self.llm, self.index, self.k = llm, index, k
        self.tel = Telemetry()

    def run(self, task_id, question, **filters):
        hits = self.index.search(question, k=self.k, **filters)
        evidence = "\n".join(f'[{h["meta"]}] {h["text"]}' for h in hits)
        system = "Answer using ONLY the evidence given. Cite sources."
        prompt = f"Question: {question}\n\nEvidence:\n{evidence}"
        answer = self.llm(system, [{"role": "user", "content": prompt}])
        alerts = self.tel.check(task_id, question=question, output=answer, evidence=evidence)
        return {"task_id": task_id, "answer": answer, "verdict": None,
                "route": {"mode": "rag"}, "alerts": [a["mode"] for a in alerts],
                "tokens": count_tokens(prompt + answer)}