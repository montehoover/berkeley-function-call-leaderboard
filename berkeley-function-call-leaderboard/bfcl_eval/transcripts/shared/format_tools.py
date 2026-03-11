"""Shared helper for formatting function definitions as compact tool signatures."""

import re


def format_func_signature(func: dict) -> tuple[str, str]:
    """Format one function as a compact signature + description.

    Returns (signature_line, description).
    """
    name = func["name"]
    params = func.get("parameters", {})
    properties = params.get("properties", {})
    required = set(params.get("required", []))

    parts = []
    for pname, pinfo in properties.items():
        ptype = pinfo.get("type", "any")
        if pname in required:
            parts.append(f"{pname}: {ptype}")
        else:
            parts.append(f"{pname}?: {ptype}")

    sig = f"{name}({', '.join(parts)})"

    desc = func.get("description", "")
    # Multi-turn func docs have verbose preambles like:
    #   "This tool belongs to the Gorilla file system. ... Tool description: Display the contents of a file."
    # Extract just the tool-specific description after "Tool description: ".
    m = re.search(r"Tool description:\s*(.+)", desc, re.DOTALL)
    if m:
        desc = m.group(1).strip()

    return sig, desc


def format_tools_available(functions: list[dict]) -> str:
    """Build the content inside a <tools_available> block."""
    entries = []
    for func in functions:
        sig, desc = format_func_signature(func)
        if desc:
            entries.append(f"{sig}\n  {desc}")
        else:
            entries.append(sig)
    return "\n\n".join(entries)


def format_system_block(functions: list[dict] | None) -> str:
    """Build a complete 'System:\\n<tools_available>...' block.

    Returns empty string if functions is None/empty.
    """
    if not functions:
        return ""

    content = format_tools_available(functions)
    return f"System:\n<tools_available>\n{content}\n</tools_available>"
