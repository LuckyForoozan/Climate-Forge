import json, re
from run_benchmark import load_index, run_set
from forge.baseline import BaselinePipeline
from forge.llm import llm

def core_score(out, gold):
    nums = re.findall(r"\d+\.?\d*", gold)
    return all(n in out for n in nums)

def mcq_score(out, gold):
    m = re.findall(r"answer:\s*\(?([a-d])", out.lower())
    return bool(m) and m[-1] == gold.lower()

if __name__ == "__main__":
    pipe = BaselinePipeline(llm, load_index(), k=2)

    core = [{"question": t["question"], "gold": t["expected_answer"]}
            for t in json.load(open("tasks/tasks.json"))]
    run_set(pipe, core, "baseline_core", core_score)

    mcq = [{"question": f'{q["Question"]}\n{q["Options"]}\nEnd with "Answer: <letter>".', "gold": q["Answer"]}
           for q in json.load(open("climaqa_mcq.json"))]
    run_set(pipe, mcq, "baseline_climaqa", mcq_score)