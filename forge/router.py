from forge.compaction import count_tokens

GLOBAL_HINTS = ("summarize", "summary", "overall", "compare", "across", "main findings", "trend", "all chapters")

class ContextRouter:
    """Route a query to full-document context or RAG based on document size and query type."""
    def __init__(self, full_doc_limit=20000, hard_limit=100000):
        self.full_doc_limit, self.hard_limit = full_doc_limit, hard_limit

    def query_type(self, query):
        q = query.lower()
        return "global" if any(h in q for h in GLOBAL_HINTS) else "lookup"

    def route(self, query, doc_text):
        if not doc_text:
            return {"mode": "rag", "tokens": 0, "query_type": self.query_type(query), "reason": "no full document"}
        size, qtype = count_tokens(doc_text), self.query_type(query)
        if size > self.hard_limit:
            mode, why = "rag", "document too large for full context"
        elif size <= self.full_doc_limit and qtype == "global":
            mode, why = "full", "small document + global question"
        elif size <= self.full_doc_limit // 4:
            mode, why = "full", "tiny document, RAG adds no value"
        else:
            mode, why = "rag", "lookup question or medium/large document"
        return {"mode": mode, "tokens": size, "query_type": qtype, "reason": why}