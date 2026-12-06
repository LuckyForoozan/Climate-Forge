import time
import os, json, re, glob
import pymupdf as fitz
from forge.knowledge import KnowledgeIndex
from forge.pipeline import Pipeline
from forge.llm import llm


def load_index(folder="data", size=200, overlap=40):
    idx = KnowledgeIndex()
    for pdf in glob.glob(f"{folder}/*.pdf"):
        for page_no, page in enumerate(fitz.open(pdf), 1):
            words = page.get_text().split()
            for i in range(0, len(words), size - overlap):
                chunk = " ".join(words[i:i + size])
                if chunk:
                    idx.add(chunk, source=os.path.basename(pdf), page=page_no)
    idx.build()
    return idx



def run_set(pipe, items, name, score):
    path = f"results_{name}.json"
    results = json.load(open(path)) if os.path.exists(path) else []
    for i, it in enumerate(items):
        if i < len(results):
            continue                      # already done in a previous run
        while True:
            try:
                r = pipe.run(f"{name}_{i}", it["question"])
                break
            except RuntimeError:
                print("Rate limit, waiting 60s...")
                time.sleep(60)
        r["correct"] = score(r["answer"], it["gold"])
        results.append(r)
        json.dump(results, open(path, "w"), indent=2)   # save after every task
        print(name, i, r["correct"], r["route"]["mode"], r["alerts"])
        time.sleep(10)
    acc = sum(r["correct"] for r in results) / len(results)
    avg_tok = sum(r["tokens"] for r in results) / len(results)
    print(f"== {name}: accuracy {acc:.2f}, avg tokens {avg_tok:.0f}")

if __name__ == "__main__":
    pipe = Pipeline(llm, load_index())

    # core tasks: adjust keys "question"/"answer" to match your JSON file
    core = [{"question": t["question"], "gold": t["expected_answer"]}
        for t in json.load(open("tasks/tasks.json"))]

    def core_score(out, gold):
       nums = re.findall(r"\d+\.?\d*", gold)
       return all(n in out for n in nums)

    run_set(pipe, core, "core", core_score)

    # ClimaQA MCQ: letter match
    mcq = [{"question": f'{q["Question"]}\n{q["Options"]}\nEnd with "Answer: <letter>".', "gold": q["Answer"]}
           for q in json.load(open("climaqa_mcq.json"))]
    def mcq_score(out, gold):
        m = re.findall(r"answer:\s*\(?([a-d])", out.lower())
        return bool(m) and m[-1] == gold.lower()
    run_set(pipe, mcq, "climaqa", mcq_score)