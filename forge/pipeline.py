from forge.blackboard import Blackboard
from forge.memory import EpisodicMemory, SemanticMemory
from forge.router import ContextRouter
from forge.agents import Agent, Researcher, Analyst, Critic
from forge.telemetry import Telemetry, recover
from forge.compaction import count_tokens

class Pipeline:
    def __init__(self, llm, index, doc_text=""):
        self.bb = Blackboard()
        self.episodic = EpisodicMemory("episodic.json")
        self.semantic = SemanticMemory("semantic.json")
        self.index, self.doc_text = index, doc_text
        self.router, self.tel = ContextRouter(), Telemetry()
        self.researcher = Researcher(llm, index, self.semantic)
        self.analyst, self.critic = Analyst(llm), Critic(llm)

    def run(self, task_id, question, **filters):
        for a in (self.researcher, self.analyst, self.critic):
            a.context = []
        bb = self.bb
        bb.init_task(task_id, question)
        bb.tasks[task_id].status = "running"
        route = self.router.route(question, self.doc_text)
        bb.write(task_id, "router", "route", route)

        # 1. Researcher (RAG or full document)
        if route["mode"] == "full":
            draft = Agent.run(self.researcher, bb, task_id, extra=f"Full document:\n{self.doc_text}")
            bb.write(task_id, "researcher", "evidence", self.doc_text)
            bb.write(task_id, "researcher", "draft", draft)
        else:
            draft = self.researcher.run(bb, task_id, **filters)
        bb.checkpoint(task_id, "researcher_done")

        # 2. Analyst
        answer = self.analyst.run(bb, task_id)
        evidence = bb.read(task_id, "researcher.evidence")
        alerts = self.tel.check(task_id, question=question, output=answer, evidence=evidence,
                                messages=self.analyst.context)
        for a in alerts:
            recover(a, self.analyst, question)
        bb.checkpoint(task_id, "analyst_done")

        # 3. Critic (one retry if it fails)
        verdict = self.critic.run(bb, task_id)
        if verdict.strip().upper().startswith("FAIL"):
            answer = self.analyst.run(bb, task_id)
            verdict = self.critic.run(bb, task_id)

        bb.tasks[task_id].status = "done"
        bb.checkpoint(task_id, "done")
        self.episodic.write(task_id, question, answer, correct=None)   # benchmark fills in correct later
        tokens = sum(count_tokens(m["content"]) for a in (self.researcher, self.analyst, self.critic) for m in a.context)
        return {"task_id": task_id, "answer": answer, "verdict": verdict, "route": route,
                "alerts": [a["mode"] for a in alerts], "tokens": tokens}