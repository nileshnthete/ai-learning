"""
DCR MCP host: lists the documents the DCR server offers as resources, reads the one you
pick, attaches it to the prompt and asks Claude your question about it.

This is the role Claude Desktop plays when you click "+" and attach something from an
MCP server. Note who decides: YOUR CODE (or you) picks the document, not Claude.

Usage (from the repo root, venv active, ANTHROPIC_API_KEY set):
    python dcr-rag/dcr_host.py                                   # list the documents
    python dcr-rag/dcr_host.py key-pair-auth "How do I rotate a key?"
"""

import asyncio
import sys
from pathlib import Path

from anthropic import AsyncAnthropic
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

MODEL = "claude-sonnet-5-5"
SERVER_SCRIPT = Path(__file__).parent / "dcr_server.py"
MAX_ATTACH_TOKENS = 30_000     # checklist question 2: "does it fit?" Bigger docs -> use search instead

INSTRUCTIONS = """<role>
You answer questions about the single document provided, and nothing else.
</role>

<rules>
1. Use only facts stated in the document, because users need answers they can verify.
2. If the document does not contain the answer, say so plainly.
</rules>

<output_format>
A short, direct answer (a few sentences or a short list).
</output_format>"""


def approx_tokens(resource):
    return (resource.meta or {}).get("approx_tokens", 0)


def print_listing(resources):
    print(f"{len(resources)} documents offered by the DCR server:\n")
    print(f"  {'~tokens':>8}  name")
    for r in sorted(resources, key=approx_tokens):
        print(f"  {approx_tokens(r):>8,}  {r.name}")


def pick(resources, wanted):
    """Find the document whose name contains what the user typed, e.g. 'key-pair-auth'."""
    matches = [r for r in resources if wanted.lower() in r.name.lower()]
    if len(matches) == 1:
        return matches[0]
    # print and return None instead of sys.exit(): exiting inside the MCP connection
    # block makes the async library dump a long traceback while shutting the server down
    if not matches:
        print(f"No document name contains '{wanted}'. Run without arguments to see the list.")
    else:
        print(f"'{wanted}' matches {len(matches)} documents - be more specific:\n  "
              + "\n  ".join(r.name for r in matches))
    return None


async def main():
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_SCRIPT)])

    async with Client(stdio_client(params)) as mcp_client:

        # 1. LIST: cheap - only names, titles and descriptions come back, no document text
        resources = (await mcp_client.list_resources()).resources

        if len(sys.argv) < 3:
            print_listing(resources)
            return

        wanted, question = sys.argv[1], " ".join(sys.argv[2:])
        resource = pick(resources, wanted)
        if resource is None:
            return
        print(f"Picked: {resource.uri}\n        {resource.description}")

        # 2. DOES IT FIT? The host decides, before reading anything
        if approx_tokens(resource) > MAX_ATTACH_TOKENS:
            print(f"Too big to attach (~{approx_tokens(resource):,} tokens > {MAX_ATTACH_TOKENS:,}). "
                  "Use search (answer.py) for this document instead.")
            return

        # 3. READ: now the full text comes back from the server
        result = await mcp_client.read_resource(resource.uri)
        text = result.contents[0].text

    # 4. ATTACH it to the prompt and ask. The document goes before the question and is
    #    marked for caching, so follow-up questions about the same document are cheap (2.5).
    system = [
        {"type": "text", "text": INSTRUCTIONS},
        {"type": "text", "text": f'<document uri="{resource.uri}">\n{text}\n</document>',
         "cache_control": {"type": "ephemeral"}},
    ]
    response = await AsyncAnthropic().messages.create(
        model=MODEL, max_tokens=1000, system=system,
        messages=[{"role": "user", "content": question}],
    )
    answer = "".join(b.text for b in response.content if b.type == "text")
    u = response.usage
    print(f"\nQ: {question}\nA: {answer}\n")
    print(f"[tokens] normal {u.input_tokens} | cache write {u.cache_creation_input_tokens} "
          f"| cache read {u.cache_read_input_tokens} | output {u.output_tokens}")


if __name__ == "__main__":
    asyncio.run(main())