"""
Flipp agent with SKILLS (Phase 2.7).

How skills load (progressive disclosure):
  1. At startup we read only the NAME and DESCRIPTION of every skills/*/SKILL.md
     and list them in the system prompt (~100 tokens per skill).
  2. Claude decides, from the description, whether a request needs a skill.
     If it does, it calls the load_skill tool.
  3. load_skill returns the full instructions, and Claude follows them.

So the skill is model-controlled, like a tool - which is why its description matters.

Usage (from the repo root, venv active, ANTHROPIC_API_KEY set):
    python flipp-agent/skill_agent.py "Make my weekly deal report for: milk, eggs, bananas"
    python flipp-agent/skill_agent.py --no-skills "Make my weekly deal report for: milk, eggs, bananas"
"""

import json
import sys
from pathlib import Path

import anthropic

import tools   # the same search_flipp / price_per_unit code used by flipp.py and flipp_server.py

MODEL = "claude-sonnet-5-5"
SKILLS_DIR = Path(__file__).parent / "skills"
MAX_TURNS = 20

client = anthropic.Anthropic()

BASE_SYSTEM = f"""<role>
You help people in Canada find grocery deals using Flipp flyer data.
</role>

<rules>
1. Use search_flipp for prices and price_per_unit for value comparisons.
2. If no postal code is given, use {tools.DEFAULT_POSTAL_CODE}.
3. Only report products, stores, prices and dates that appear in the tool results. Never guess
   a missing size or price.
</rules>"""

FLIPP_TOOLS = [
    {
        "name": "search_flipp",
        "description": (
            "Search current Canadian grocery flyer deals on Flipp near a postal code. Returns up to "
            "`limit` unique items with product name, store, price text and the date the deal ends. "
            "Only report prices and sizes that appear in these results; never estimate missing ones."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Item to search for, e.g. 'milk'"},
                "postal_code": {"type": "string", "description": "Canadian postal code, e.g. 'N2L 3G1'"},
                "limit": {"type": "integer", "description": "How many results to return"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "price_per_unit",
        "description": (
            "Calculate price per unit so products in different pack sizes can be compared. "
            "Sizes in L/ml give price per L, g/kg/lb give price per kg, counts give price per item. "
            "Only compare results with the same unit. If a product has no size, don't guess one."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "price": {"type": "number", "description": "A single price in dollars, e.g. 4.99"},
                "size": {"type": "string", "description": "Text containing the size, e.g. 'Neilson 2% Milk 4 L'"},
            },
            "required": ["price", "size"],
        },
    },
]

LOAD_SKILL_TOOL = {
    "name": "load_skill",
    "description": "Load the full instructions of one of the available skills. Call it before starting a task that matches the skill's description.",
    "input_schema": {
        "type": "object",
        "properties": {"name": {"type": "string", "description": "Skill name, exactly as listed"}},
        "required": ["name"],
    },
}


# ---------- 1. Skills: discover (cheap) and load (on demand) ----------

def parse_skill(path):
    """A SKILL.md is: --- frontmatter (name, description) --- then the instructions."""
    _, frontmatter, body = path.read_text().split("---", 2)
    meta = {}
    for line in frontmatter.strip().splitlines():
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip()
    return meta, body.strip()


def discover_skills():
    """Read ONLY name + description of each skill. The body stays on disk until loaded."""
    skills = {}
    for path in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        meta, _ = parse_skill(path)
        skills[meta["name"]] = {"description": meta["description"], "path": path}
    return skills


def load_skill(skills, name):
    if name not in skills:
        raise ValueError(f"No skill named '{name}'. Available: {', '.join(skills)}")
    _, body = parse_skill(skills[name]["path"])
    return body


def build_system(skills):
    if not skills:
        return BASE_SYSTEM
    listing = "\n".join(f'<skill name="{n}">{s["description"]}</skill>' for n, s in skills.items())
    return f"""{BASE_SYSTEM}

<available_skills>
{listing}
</available_skills>

When a request matches a skill's description, call load_skill with that name before doing
anything else, then follow the instructions it returns. Do not load a skill for requests
its description does not cover."""


# ---------- 2. The agent loop (same pattern as flipp.py) ----------

def run_tool(skills, name, args):
    if name == "search_flipp":
        return tools.search_flipp(**args)
    if name == "price_per_unit":
        return tools.price_per_unit(**args)
    if name == "load_skill":
        return load_skill(skills, args["name"])
    raise ValueError(f"Unknown tool {name}")


def run_agent(question, use_skills=True):
    """Returns (answer, calls). calls records every tool call, for the evals."""
    skills = discover_skills() if use_skills else {}
    system = build_system(skills)
    tool_list = FLIPP_TOOLS + ([LOAD_SKILL_TOOL] if skills else [])
    messages = [{"role": "user", "content": question}]
    calls = []

    for _ in range(MAX_TURNS):
        response = client.messages.create(
            model=MODEL, max_tokens=3000, system=system, tools=tool_list, messages=messages
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            answer = "".join(b.text for b in response.content if b.type == "text")
            return answer, calls

        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            try:
                output = run_tool(skills, block.name, block.input)
                content, is_error = (output if isinstance(output, str) else json.dumps(output)), False
            except Exception as e:
                output, content, is_error = {"error": str(e)}, f"Error: {e}", True
            calls.append({"tool": block.name, "input": block.input,
                          "output": "(skill instructions)" if block.name == "load_skill" else output})
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": content, "is_error": is_error})
        messages.append({"role": "user", "content": results})

    return f"Stopped after {MAX_TURNS} turns without a final answer.", calls


def first_turn_tools(question):
    """Cheap trigger check: one API call, return the tools Claude chose on its first turn."""
    skills = discover_skills()
    response = client.messages.create(
        model=MODEL, max_tokens=1000, system=build_system(skills),
        tools=FLIPP_TOOLS + [LOAD_SKILL_TOOL],
        messages=[{"role": "user", "content": question}],
    )
    return [b.name for b in response.content if b.type == "tool_use"]


if __name__ == "__main__":
    args = sys.argv[1:]
    use_skills = "--no-skills" not in args
    question = " ".join(a for a in args if a != "--no-skills") or \
        "Make my weekly deal report for: milk, eggs, bananas"
    answer, calls = run_agent(question, use_skills)
    for c in calls:
        print(f"[tool] {c['tool']}({c['input']})")
    print("\n" + answer)