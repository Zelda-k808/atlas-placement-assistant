"""Lightweight BM25 + keyword policy document retriever for docs/."""
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

from rank_bm25 import BM25Okapi

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "is", "it", "me", "my", "of",
    "on", "or", "should", "the", "to", "what", "when", "where", "which",
    "who", "will", "with", "you", "your",
}

_SYNONYMS = {
    "cgpa": ["grade", "gpa", "cutoff", "cut-off"],
    "crp": ["career", "readiness", "program"],
    "ppo": ["pre-placement", "preplacement", "internship"],
    "ctc": ["salary", "package", "lpa", "fixed", "variable", "bonus", "esop", "tier"],
    "tier": ["one-offer", "offer", "lpa"],
    "withdraw": ["withdrawal", "drop", "cancel", "penalty", "debarment"],
    "withdrawal": ["withdraw", "penalty", "debarment"],
    "register": ["registration", "apply", "deadline"],
    "registration": ["register", "portal", "deadline"],
    "resume": ["cv", "template", "pdf", "profile"],
    "eligible": ["eligibility", "backlog", "backlogs", "attendance"],
    "eligibility": ["eligible", "backlog", "backlogs", "attendance"],
    "hours": ["timing", "timings", "support", "open", "closed", "weekend"],
    "optout": ["opt-out", "higher", "studies"],
    "offcampus": ["off-campus", "noc"],
    "dress": ["attire", "formal", "conduct", "reporting"],
}


def _tokenize(text: str, expand_synonyms: bool = False) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    if expand_synonyms:
        folded = []
        for tok in filtered:
            singular = tok[:-1] if tok.endswith("s") and tok[:-1] in _SYNONYMS else tok
            folded.append(singular)
        filtered = folded
    if not expand_synonyms:
        return filtered
    expanded = list(filtered)
    for tok in filtered:
        expanded.extend(_SYNONYMS.get(tok, []))
    return expanded


def _intent_boost(query: str, content: str) -> float:
    """Small additive boost when the question is about the tier bands themselves."""
    q = query.lower()
    asks_for_bands = re.search(r"\btiers?\b", q) and not re.search(
        r"\b(counted|count|fixed|variable|bonus|esop|parts|component|breakup|break-up)\b",
        q,
    )
    text = content.lower()
    if asks_for_bands and all(label in text for label in ("tier 1", "tier 2", "tier 3")):
        return 6.0
    return 0.0


class PolicyRetriever:
    """Indexes all .txt policy files in docs/ using BM25."""

    def __init__(self, docs_dir: Optional[str] = None):
        if docs_dir is None:
            docs_dir = str(Path(__file__).resolve().parent / "docs")
        self.docs_dir = Path(docs_dir)
        self.docs: Dict[str, Dict[str, str]] = {}
        self._filenames: List[str] = []
        self._corpus_tokens: List[List[str]] = []
        self._bm25: Optional[BM25Okapi] = None
        self._load_docs()

    def _load_docs(self) -> None:
        if not self.docs_dir.exists():
            return
        for path in sorted(self.docs_dir.glob("*.txt")):
            content = path.read_text(encoding="utf-8").strip()
            lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
            title = lines[0] if lines else path.stem
            self.docs[path.name] = {
                "file": path.name,
                "title": title,
                "content": content,
            }
            self._filenames.append(path.name)
            # Include filename stem words twice to boost topic-name matches
            stem_words = path.stem.replace("_", " ")
            doc_text = f"{stem_words} {stem_words} {content}"
            self._corpus_tokens.append(_tokenize(doc_text, expand_synonyms=False))

        if self._corpus_tokens:
            self._bm25 = BM25Okapi(self._corpus_tokens)

    def list_docs(self) -> List[Dict[str, str]]:
        """Return filename and title for every loaded policy document."""
        return [
            {"file": name, "title": self.docs[name]["title"]}
            for name in self._filenames
        ]

    def read_doc(self, filename: str) -> Dict[str, object]:
        """Return full content of a single policy document by filename."""
        clean = os.path.basename(str(filename).strip())
        if clean not in self.docs and not clean.endswith(".txt"):
            clean = f"{clean}.txt"
        doc = self.docs.get(clean)
        if not doc:
            return {
                "found": False,
                "message": f"Policy document '{filename}' not found.",
                "available_files": self._filenames,
            }
        return {"found": True, **doc}

    def score(self, query: str, filename: str) -> float:
        """BM25 score of one policy file for a query. Unknown files score 0."""
        clean = os.path.basename(str(filename).strip())
        if clean not in self.docs:
            return 0.0
        if not self._bm25:
            return 0.0
        q_tokens = _tokenize(query, expand_synonyms=True)
        if not q_tokens:
            return 0.0
        scores = self._bm25.get_scores(q_tokens)
        try:
            idx = self._filenames.index(clean)
        except ValueError:
            return 0.0
        return float(scores[idx]) + _intent_boost(query, self.docs[clean]["content"])

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, object]]:
        """Retrieve the policy documents that actually match a query.

        Hits far below the best score are dropped so a 7B model is not handed
        a neighbouring policy and invited to invent extra rules.
        """
        if not self._bm25 or not self._filenames:
            return []
        q_tokens = _tokenize(query, expand_synonyms=True)
        if not q_tokens:
            return []
        raw_scores = self._bm25.get_scores(q_tokens)
        scores = []
        for fname, score in zip(self._filenames, raw_scores):
            scores.append(float(score) + _intent_boost(query, self.docs[fname]["content"]))
        ranked = sorted(
            zip(self._filenames, scores),
            key=lambda item: item[1],
            reverse=True,
        )
        top_score = float(ranked[0][1]) if ranked else 0.0
        if top_score <= 0:
            return []
        floor = max(0.35, 0.45 * top_score)
        results = []
        for fname, score in ranked:
            if float(score) < floor:
                break
            doc = self.docs[fname]
            results.append(
                {
                    "file": fname,
                    "title": doc["title"],
                    "score": round(float(score), 4),
                    "content": doc["content"],
                }
            )
            if len(results) >= max(1, int(top_k)):
                break
        return results
