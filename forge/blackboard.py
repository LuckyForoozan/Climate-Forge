import json, time
from dataclasses import dataclass, field, asdict
from pathlib import Path

@dataclass
class TaskState:
    task_id: str
    question: str
    status: str = "pending"          # pending | running | done | failed
    notes: dict = field(default_factory=dict)   # per-agent outputs
    history: list = field(default_factory=list)
    checkpoints: list = field(default_factory=list)

class Blackboard:
    def __init__(self, path="blackboard.json"):
        self.path = Path(path)
        self.tasks: dict[str, TaskState] = {}

    def init_task(self, task_id, question):
        self.tasks[task_id] = TaskState(task_id, question)
        return self.tasks[task_id]

    def write(self, task_id, agent, key, value):
        t = self.tasks[task_id]
        t.notes[f"{agent}.{key}"] = value
        t.history.append({"t": time.time(), "agent": agent, "key": key})

    def read(self, task_id, key=None):
        t = self.tasks[task_id]
        return t.notes if key is None else t.notes.get(key)

    def checkpoint(self, task_id, label):
        t = self.tasks[task_id]
        t.checkpoints.append({"label": label, "notes": dict(t.notes)})
        self.save()

    def save(self):
        self.path.write_text(json.dumps({k: asdict(v) for k, v in self.tasks.items()}, indent=2))