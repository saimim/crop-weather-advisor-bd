"""Tiny retrieval layer over data/knowledge/*.md (TF-IDF, works offline, no vector DB needed)."""

from __future__ import annotations

import re
import threading

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import SETTINGS

# Bangla farming words -> English keywords, so Bangla questions match the English notes
BN_EXPANSION = {
    "রোগ": "disease", "পোকা": "pest insect", "সেচ": "irrigation water", "পানি": "water irrigation",
    "সার": "fertilizer urea", "বপন": "sowing", "বোনা": "sowing", "রোপণ": "transplanting planting",
    "বীজ": "seed seedbed", "বীজতলা": "seedbed", "চারা": "seedling seedbed", "দাম": "price market",
    "বাজার": "market price", "বিক্রি": "sell market", "সংরক্ষণ": "storage store", "গুদাম": "storage",
    "বন্যা": "flood", "ঢল": "flash flood", "শীত": "cold wave", "কুয়াশা": "fog", "গরম": "heat", "তাপ": "heat temperature",
    "খরা": "drought dry", "বৃষ্টি": "rain", "ঝড়": "cyclone storm", "ঘূর্ণিঝড়": "cyclone", "লবণ": "salinity",
    "ব্লাস্ট": "blast", "ধসা": "late blight", "মড়ক": "blight", "জাত": "variety varieties", "আগাছা": "weed",
    "কাটা": "harvest", "তোলা": "harvest", "শুকানো": "drying", "ফড়িং": "planthopper", "মাজরা": "stem borer",
    "জাব": "aphid", "ছত্রাক": "fungicide fungus", "কীটনাশক": "pesticide insecticide", "হাওর": "haor flash flood",
    "বোরো": "boro rice", "আমন": "aman rice", "আউশ": "aus rice", "ধান": "rice paddy", "গম": "wheat", "আলু": "potato",
    "পাট": "jute", "ভুট্টা": "maize", "সরিষা": "mustard", "ফলন": "yield",
}

_LOCK = threading.Lock()
_INDEX: dict | None = None


def _chunks() -> list[dict]:
    out = []
    folder = SETTINGS.knowledge_dir
    for path in sorted(folder.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        text = path.read_text(encoding="utf-8")
        title_match = re.search(r"^#\s+(.+)$", text, flags=re.M)
        title = title_match.group(1).strip() if title_match else path.stem
        parts = re.split(r"^##\s+", text, flags=re.M)
        for part in parts[1:]:
            lines = part.strip().splitlines()
            heading = lines[0].strip()
            body = " ".join(l.strip() for l in lines[1:] if l.strip())
            out.append({"source": path.name, "title": title, "section": heading, "text": body})
    return out


def _expand(query: str) -> str:
    extra = [en for bn, en in BN_EXPANSION.items() if bn in query]
    return query + " " + " ".join(extra)


_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > 4 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower())]


def _build() -> dict:
    docs = _chunks()
    corpus = [f"{d['title']} {d['section']} {d['section']} {d['text']}" for d in docs]
    vec = TfidfVectorizer(tokenizer=_tokenize, token_pattern=None, lowercase=False, ngram_range=(1, 2), sublinear_tf=True,
                          stop_words=[_stem(w) for w in ENGLISH_STOP_WORDS])
    matrix = vec.fit_transform(corpus) if corpus else None
    return {"docs": docs, "vec": vec, "matrix": matrix}


def index() -> dict:
    global _INDEX
    with _LOCK:
        if _INDEX is None:
            _INDEX = _build()
        return _INDEX


def reload() -> None:
    global _INDEX
    with _LOCK:
        _INDEX = None


def search(query: str, k: int = 3, crop: str | None = None) -> list[dict]:
    idx = index()
    if not idx["docs"]:
        return []
    q = _expand(query)
    if crop:
        from .districts import CROPS

        q += f" {CROPS.get(crop, {}).get('name', crop)} {crop}"
    sims = cosine_similarity(idx["vec"].transform([q]), idx["matrix"]).ravel()
    order = sims.argsort()[::-1][:k]
    return [
        {**idx["docs"][i], "score": round(float(sims[i]), 3)}
        for i in order
        if sims[i] > 0.02
    ]
