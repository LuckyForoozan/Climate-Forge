# Climate-Forge

Climate Forge is a multi-agent, evidence-grounded Question-Answering and benchmarking system built over IPCC AR6 Working Group 1 climate science reports. Instead of relying on a single retrieval-and-prompt call, it coordinates three isolated AI agents—a Researcher, an Analyst, and a Critic—through a shared blackboard with context compaction, persistent memory, and automated telemetry checks.

## Architecture Diagram
<img width="1266" height="1386" alt="image" src="https://github.com/user-attachments/assets/1cb01a64-17ea-4700-bf7f-530b5569c263" />

## Technologies Used
![python](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)
![served with](https://img.shields.io/badge/served_with-Groq-F55036)
![model](https://img.shields.io/badge/model-openai%2Fgpt--oss--120b-5B3FD1)
![embeddings](https://img.shields.io/badge/embeddings-all--MiniLM--L6--v2-F7C948)
![retrieval](https://img.shields.io/badge/retrieval-BM25_%2B_vectors-2E8B57)
![pdf](https://img.shields.io/badge/pdf-PyMuPDF-0B7285)
![UI](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![benchmark](https://img.shields.io/badge/benchmark-ClimaQA-1F6FB2)
![data](https://img.shields.io/badge/data-IPCC_AR6_WG1-3A7D44)


## Results (gpt-oss-120b, K=2)

| Benchmark | Baseline acc. | Climate Forge acc. | Baseline tokens | Climate Forge tokens |
|---|---|---|---|---|
| Core (12 tasks) | 0.33 | 0.42 | 678 | 2517 |
| ClimaQA (50 questions) | 0.46 | 0.86 | 604 | 2915 |

Core has only 12 tasks, so its difference is not conclusive. Climate Forge uses about 4-5x more tokens, and retrieval with K=2 can miss multi-document facts.

