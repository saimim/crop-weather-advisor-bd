"""Check that the LLM in .env works, then run one real question through the full AI pipeline.

    python scripts/test_llm.py
    python scripts/test_llm.py "রংপুরে আলুর নাবি ধসা রোগের ঝুঁকি আছে কি?"
"""

import sys

import _bootstrap  # noqa: F401

from backend import ai_pipeline
from backend.llm_client import CLIENT, LLMError

if __name__ == "__main__":
    print(f"Provider : {CLIENT.provider}")
    print(f"Endpoint : {CLIENT.base_url or '-'}")
    print(f"Models   : {', '.join(CLIENT.models) or '-'}")
    ok, reason = CLIENT.is_configured()
    if not ok:
        print(f"\nNot configured: {reason}")
        sys.exit(1)

    print("\n1) Ping ...")
    try:
        res = CLIENT.ping()
        print(f"   OK in {res.elapsed_s}s from {res.model}: {res.text[:80]!r}")
    except LLMError as exc:
        print(f"   FAILED: {exc}")
        sys.exit(1)

    question = sys.argv[1] if len(sys.argv) > 1 else "Will it rain in Bogura this week? What should I do with my Boro seedbed?"
    lang = "bn" if ai_pipeline.BN_RE.search(question) else "en"
    print(f"\n2) Full pipeline ({lang}): {question}")
    resp = ai_pipeline.run_question(question, "Bogura", "boro", lang)
    print(f"   mode={resp.mode} model={resp.model} tools={resp.tools_used} timings={resp.timings}")
    if resp.notice:
        print(f"   notice: {resp.notice}")
    print("\n" + resp.markdown)
