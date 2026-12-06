from forge.compaction import ContextCompactor

class Agent:
    """Isolated agent: own context window, reads only the blackboard keys it is allowed to see."""
    def __init__(self, role, system, reads, llm, budget=3000):
        self.role, self.system, self.reads, self.llm = role, system, reads, llm
        self.context = []                       # private, never shared
        self.compactor = ContextCompactor(budget=budget)

    def run(self, bb, task_id, extra=""):
        notes = bb.read(task_id)
        visible = {k: v for k, v in notes.items() if k in self.reads}   # scoped view
        prompt = f"Question: {bb.tasks[task_id].question}\n\nInputs:\n{visible}\n\n{extra}"
        self.context.append({"role": "user", "content": prompt})
        self.context, _ = self.compactor.compact(self.context)
        out = self.llm(self.system, self.context)      # llm(system, messages) -> str
        self.context.append({"role": "assistant", "content": out})
        return out

class Researcher(Agent):
    def __init__(self, llm, index, semantic):
        super().__init__("researcher", "Answer using ONLY the evidence given. Cite sources.", [], llm)
        self.index, self.semantic = index, semantic

    def run(self, bb, task_id, **filters):
        q = bb.tasks[task_id].question
        hits = self.index.search(q, k=2, **filters)
        facts = self.semantic.search(q)
        evidence = "\n".join(f'[{h["meta"]}] {h["text"]}' for h in hits) + "\n" + "\n".join(f["text"] for f in facts)
        out = super().run(bb, task_id, extra=f"Evidence:\n{evidence}")
        bb.write(task_id, self.role, "evidence", evidence)
        bb.write(task_id, self.role, "draft", out)
        return out

class Analyst(Agent):
    def __init__(self, llm):
        super().__init__("analyst", "Reason step by step from the researcher's draft and give a final answer.",
                         ["researcher.evidence", "researcher.draft"], llm)
    def run(self, bb, task_id):
        out = super().run(bb, task_id)
        bb.write(task_id, self.role, "answer", out)
        return out

class Critic(Agent):
    def __init__(self, llm):
        super().__init__("critic", "Check the answer against the evidence. Reply PASS or FAIL with a reason.",
                         ["researcher.evidence", "analyst.answer"], llm)
    def run(self, bb, task_id):
        out = super().run(bb, task_id)
        bb.write(task_id, self.role, "verdict", out)
        return out