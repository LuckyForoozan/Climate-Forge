

from datasets import load_dataset
import json

ds = load_dataset("UCSD-GENIE/ClimaQA", "Gold")["mcq"]
ds = ds.map(lambda x: {"n": len(str(dict(x)))}).sort("n")
ds = ds.select(range(min(50, len(ds)))).remove_columns("n")
json.dump(ds.to_list(), open("climaqa_mcq.json", "w"), indent=2)

