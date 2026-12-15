"""Output renderers package for Markdown, XML, and Rich terminal diagnostics."""

from paperpack.renderers.writer import (
    compute_markdown_fence,
    print_summary_panel,
    render_markdown,
    render_pack_result,
    render_xml,
    wrap_markdown_code_block,
    wrap_xml_cdata,
    write_output_atomic,
)

__all__ = [
    "compute_markdown_fence",
    "print_summary_panel",
    "render_markdown",
    "render_pack_result",
    "render_xml",
    "wrap_markdown_code_block",
    "wrap_xml_cdata",
    "write_output_atomic",
]
