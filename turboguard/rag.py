"""Retrieval-augmented answers over the maintenance notes in knowledge/."""
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from .llm import chat

KNOWLEDGE = Path(__file__).resolve().parents[1] / "knowledge"


class Retriever:
    def __init__(self, folder: Path = KNOWLEDGE):
        self.chunks = []
        for f in sorted(folder.glob("*.md")):
            for section in f.read_text().split("\n## ")[1:]:
                self.chunks.append({"source": f"{f.name} > {section.splitlines()[0]}", "text": section})
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform(c["text"] for c in self.chunks)

    def search(self, query: str, k: int = 3) -> list[dict]:
        scores = (self.matrix @ self.vec.transform([query]).T).toarray().ravel()
        order = scores.argsort()[::-1][:k]
        return [self.chunks[i] | {"score": float(scores[i])} for i in order if scores[i] > 0]

    def answer(self, question: str) -> dict:
        hits = self.search(question)
        if not hits:
            return {"answer": "No relevant maintenance note found.", "sources": [], "generated": False}
        context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        text = chat("Answer only from the context and cite sources in brackets. "
                    "If the context is insufficient, say so.", f"{context}\n\nQuestion: {question}")
        return {"answer": text or hits[0]["text"], "sources": [h["source"] for h in hits],
                "generated": text is not None}
