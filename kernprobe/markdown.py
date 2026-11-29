"""Literal text for Markdown tables."""


_ESCAPED = {ord(char): f"&#{ord(char)};" for char in "\\|`*_~[]()!<>&:@."}


def literal_cell(value: object) -> str:
    """Keep table delimiters and inline Markdown or HTML inert."""
    return str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ").translate(_ESCAPED)
