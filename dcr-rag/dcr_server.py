"""
DCR MCP server: exposes each DCR document in data/docs/ as an MCP RESOURCE.

Tools vs resources:
  - a TOOL is something the MODEL decides to call (like search_flipp)
  - a RESOURCE is content the HOST APP decides to read and attach to the prompt

Each document gets an address (URI) like  doc://docs-snowflake-com-en-user-guide-key-pair-auth
plus a description with its approximate size, so a host can decide whether it fits.

IMPORTANT: this is a stdio server - never print() here (stdout carries MCP messages).
"""

import logging
from pathlib import Path

from mcp.server import MCPServer

DOCS_DIR = Path(__file__).parent / "data" / "docs"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

mcp = MCPServer("dcr-docs")


def read_header(path):
    """ingest.py starts every file with 'SOURCE: <url>' and 'TITLE: <title>' lines."""
    lines = path.read_text().splitlines()
    source = lines[0].removeprefix("SOURCE:").strip() if lines else ""
    title = lines[1].removeprefix("TITLE:").strip() if len(lines) > 1 else path.stem
    return source, title


def register_document(path):
    """Register one document as a resource. Only the name, title and description are sent
    when a host LISTS resources; the full text is read only when a host READS this one."""
    source, title = read_header(path)
    approx_tokens = len(path.read_text()) // 4        # ~4 characters per token

    @mcp.resource(
        f"doc://{path.stem}",
        name=path.stem,
        title=title,
        description=f"{title} (~{approx_tokens:,} tokens). Source: {source}",
        mime_type="text/plain",
        meta={"approx_tokens": approx_tokens, "source": source},   # machine-readable size for the host
    )
    def read_document() -> str:
        logger.info("read_resource %s", path.stem)
        return path.read_text()


for doc_path in sorted(DOCS_DIR.glob("*.txt")):
    register_document(doc_path)


if __name__ == "__main__":
    mcp.run(transport="stdio")