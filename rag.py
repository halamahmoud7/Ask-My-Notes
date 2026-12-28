"""Ask My Notes: a small Retrieval-Augmented Generation (RAG) pipeline."""
import json
import os
import re
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

NOT_FOUND = "I could not find this in your notes."

STOPWORDS = set(
    "a an and are as at be by can do does for from how i in is it its of on or "
    "that the this to was what when where which who why with you your "
    "work works difference between "
    "ما ماذا هو هي هل في من على إلى عن مع أن كيف متى أين لماذا التي الذي هذا هذه و أو".split()
)


@dataclass
class Chunk:
    source: str
    text: str


def stem(word: str) -> str:
    """Very light stemming: the Arabic article and the English plural."""
    if word.startswith("ال") and len(word) > 4:
        return word[2:]
    if word.isascii() and len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def normalize(text: str) -> str:
    """Lowercase, unify Arabic letter variants and drop common words."""
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text.lower())  # diacritics
    text = re.sub("[أإآ]", "ا", text).replace("ى", "ي").replace("ة", "ه")
    words = re.findall(r"\w+", text)
    stop = {re.sub("[أإآ]", "ا", w).replace("ى", "ي") for w in STOPWORDS}
    return " ".join(stem(w) for w in words if w not in stop)


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def split_text(text: str, max_words: int = 90, overlap: int = 20) -> list[str]:
    """Split by paragraph; long paragraphs become overlapping word windows."""
    chunks = []
    for paragraph in re.split(r"\n\s*\n", text):
        words = paragraph.split()
        if not words or (len(words) < 6 and paragraph.lstrip().startswith("#")):
            continue  # empty paragraph or a bare heading
        start = 0
        while start < len(words):
            chunks.append(" ".join(words[start : start + max_words]))
            if start + max_words >= len(words):
                break
            start += max_words - overlap
    return chunks


class NotesIndex:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("No text found. Add .txt, .md or .pdf files.")
        self.chunks = chunks
        # Word-level TF-IDF: a passage must share real words with the question.
        self.vectorizer = TfidfVectorizer(
            preprocessor=normalize, token_pattern=r"\w+", sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform(c.text for c in chunks)

    @classmethod
    def from_folder(cls, folder: str) -> "NotesIndex":
        chunks = []
        for path in sorted(Path(folder).rglob("*")):
            if path.suffix.lower() in {".txt", ".md", ".pdf"}:
                chunks += [Chunk(path.name, t) for t in split_text(read_file(path))]
        return cls(chunks)

    def search(self, question: str, k: int = 3, min_score: float = 0.08):
        query = self.vectorizer.transform([question])
        scores = (self.matrix @ query.T).toarray().ravel()  # cosine similarity
        best = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] >= min_score]


def build_prompt(question: str, results) -> str:
    context = "\n\n".join(
        f"[{n}] ({chunk.source}) {chunk.text}" for n, (chunk, _) in enumerate(results, 1)
    )
    return (
        "Answer the question using ONLY the context below. Cite sources like [1]. "
        f"If the context does not contain the answer, reply: {NOT_FOUND} "
        "Reply in the language of the question.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )


def generate(prompt: str) -> str:
    """Call any OpenAI-compatible chat API (Ollama, or a hosted provider)."""
    headers = {"Content-Type": "application/json"}
    if os.getenv("LLM_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['LLM_API_KEY']}"
    body = {
        "model": os.environ["LLM_MODEL"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }
    request = urllib.request.Request(
        os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def answer(index: NotesIndex, question: str):
    """Return (answer_text, retrieved_results)."""
    results = index.search(question)
    if not results:
        return NOT_FOUND, []
    if os.getenv("LLM_BASE_URL") and os.getenv("LLM_MODEL"):
        return generate(build_prompt(question, results)), results
    chunk = results[0][0]  # no LLM configured: show the best passage as it is
    return f"{chunk.text} [1]", results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Usage: python rag.py "your question" [notes_folder]')
    folder = sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parent / "data"
    text, sources = answer(NotesIndex.from_folder(folder), sys.argv[1])
    print(text)
    for n, (chunk, score) in enumerate(sources, 1):
        print(f"  [{n}] {chunk.source} (score {score:.2f})")
