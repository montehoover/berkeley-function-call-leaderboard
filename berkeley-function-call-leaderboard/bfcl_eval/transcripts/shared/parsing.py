"""Shared parsing and formatting helpers used by transcript converters."""

import json


def parse_args(raw_args) -> dict:
    """Parse function call arguments that may be a JSON string or a dict."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            return json.loads(raw_args)
        except (json.JSONDecodeError, TypeError):
            return {}
    return {}


def format_arg_val(value):
    """Format one function argument value."""
    if isinstance(value, str):
        return f'"{value}"'
    return repr(value)


def format_func_call(func_name: str, args: dict) -> str:
    """Format a function call in func(k=v) form."""
    parts = [f"{k}={format_arg_val(v)}" for k, v in args.items()]
    return f"{func_name}({', '.join(parts)})"
