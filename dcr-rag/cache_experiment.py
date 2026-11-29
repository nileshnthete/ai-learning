"""
Phase 2.5: prompt caching experiment.

Instead of RAG, put the DCR documents straight into the prompt (the "long context" option),
ask the same questions twice, once without caching and once with it, and compare
cost and speed.

Usage (from the repo root, venv active, ANTHROPIC_API_KEY set):
    python dcr-rag/cache_experiment.py
"""

import time
from pathlib import Path

import anthropic

MODEL = "claude-sonnet-5-5"
DOCS_DIR = Path(__file__).parent / "data" / "docs"
SKIP_PREFIX = "docs-aws-amazon-com-pdfs"   # the 292K-token AWS PDF is too big for this experiment
CORPUS_BUDGET = 80_000                     # rough token cap; lower it if you get rate-limit errors

# Sonnet 5.5 prices, $ per million INPUT tokens (from the prompt caching docs)
PRICE_INPUT = 2.00         # normal input
PRICE_CACHE_WRITE = 2.50   # first time the prefix is stored (1.25x)
PRICE_CACHE_READ = 0.10    # every later reuse (0.05x)

QUESTIONS = [
    "How do I rotate a Snowflake key pair?",
    "How long does someone stay on a Google Customer Match list?",
    "Which company did LiveRamp acquire to strengthen its clean room?",
    "What is the difference between a provider and a consumer in a Snowflake clean room?",
    "How does Amazon Athena connect to Snowflake for federated queries?",
    "Who is the CEO of Snowflake?",   # not in the documents: should be refused
]

INSTRUCTIONS = """<role>
You answer questions about data clean rooms and the platforms around them
(Snowflake, Databricks, AWS Clean Rooms, Meta, Google) using ONLY the documents provided.
</role>

<rules>
1. Use only facts stated in the documents, because users need answers they can verify.
2. Cite the document id for each fact, like [3].
3. If the documents do not contain the answer, say so plainly and stop.
</rules>

<output_format>
A short, direct answer (a few sentences), with citations.
</output_format>"""


def load_corpus():
    """Read the docs (except the big AWS PDF) and wrap each in <document> tags."""
    parts, used = [], 0
    for path in sorted(DOCS_DIR.glob("*.txt")):
        if path.name.startswith(SKIP_PREFIX):
            continue
        text = path.read_text()
        estimate = len(text) // 4          # ~4 characters per token, good enough to stay under budget
        if used + estimate > CORPUS_BUDGET:
            continue
        used += estimate
        parts.append(f'<document id="{len(parts) + 1}" file="{path.name}">\n{text}\n</document>')
    return "<documents>\n" + "\n".join(parts) + "\n</documents>", len(parts)


def build_system(corpus, cached):
    """Two system blocks: the instructions, then the documents.
    With cached=True, the documents block gets a cache breakpoint: everything up to
    and including it (tools -> system) becomes the reusable prefix."""
    docs_block = {"type": "text", "text": corpus}
    if cached:
        docs_block["cache_control"] = {"type": "ephemeral"}   # 5-minute cache
    return [{"type": "text", "text": INSTRUCTIONS}, docs_block]


def ask(client, system, question):
    """Stream the answer so we can time the first token (what a user waits for)."""
    start = time.perf_counter()
    first_token = None
    with client.messages.stream(
        model=MODEL,
        max_tokens=1000,
        system=system,
        messages=[{"role": "user", "content": question}],
    ) as stream:
        for _ in stream.text_stream:
            if first_token is None:
                first_token = time.perf_counter() - start
        message = stream.get_final_message()
    total = time.perf_counter() - start
    return message, first_token or total, total


def input_cost(usage):
    """Input cost of one call. Total input = normal + cache write + cache read tokens."""
    written = usage.cache_creation_input_tokens or 0
    read = usage.cache_read_input_tokens or 0
    return (usage.input_tokens * PRICE_INPUT + written * PRICE_CACHE_WRITE + read * PRICE_CACHE_READ) / 1_000_000


def run(client, corpus, cached):
    label = "WITH cache" if cached else "WITHOUT cache"
    print(f"\n{label}")
    print(f"  {'#':<3}{'normal in':>10}{'cache write':>13}{'cache read':>12}{'1st token':>11}{'total':>8}{'input $':>10}")
    system = build_system(corpus, cached)
    rows = []
    for n, question in enumerate(QUESTIONS, 1):
        message, first, total = ask(client, system, question)
        u = message.usage
        cost = input_cost(u)
        rows.append({"first": first, "total": total, "cost": cost, "message": message})
        print(f"  {n:<3}{u.input_tokens:>10,}{(u.cache_creation_input_tokens or 0):>13,}"
              f"{(u.cache_read_input_tokens or 0):>12,}{first:>10.1f}s{total:>7.1f}s{cost:>10.4f}")
    return rows


def avg(values):
    return sum(values) / len(values)


def main():
    client = anthropic.Anthropic(max_retries=6)   # the SDK waits and retries on rate limits
    corpus, n_docs = load_corpus()

    tokens = client.messages.count_tokens(
        model=MODEL,
        system=build_system(corpus, cached=False),
        messages=[{"role": "user", "content": QUESTIONS[0]}],
    ).input_tokens
    print(f"Corpus: {n_docs} documents, {tokens:,} tokens per request")

    plain = run(client, corpus, cached=False)
    cached = run(client, corpus, cached=True)

    # cached[0] pays to WRITE the cache; the rest READ it
    later = cached[1:]
    print("\nSUMMARY")
    print(f"  Without cache: {avg([r['first'] for r in plain]):.1f}s to first token, "
          f"${avg([r['cost'] for r in plain]):.4f} input cost per question")
    print(f"  With cache, 1st call (writes cache): {cached[0]['first']:.1f}s, ${cached[0]['cost']:.4f}")
    print(f"  With cache, later calls (read cache): {avg([r['first'] for r in later]):.1f}s, "
          f"${avg([r['cost'] for r in later]):.4f} per question")
    saving = 1 - sum(r["cost"] for r in cached) / sum(r["cost"] for r in plain)
    print(f"  Input cost for all {len(QUESTIONS)} questions: "
          f"${sum(r['cost'] for r in plain):.3f} without vs ${sum(r['cost'] for r in cached):.3f} with "
          f"({saving:.0%} cheaper)")

    print("\nANSWERS (cached run, to check they still make sense)")
    for question, r in zip(QUESTIONS, cached):
        text = "".join(b.text for b in r["message"].content if b.type == "text")
        print(f"\nQ: {question}\nA: {text.strip()[:400]}")


if __name__ == "__main__":
    main()