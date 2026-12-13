# Seam boundary

Three repositories connect Engrava to something else, and each owns exactly one
seam. The paragraph between the two markers below is the canonical wording of
that split. `scripts/check_repo_hygiene.py` checks that `README.md` still carries
it verbatim (whitespace and blockquote markers aside), so a catch-all name like
"integrations" cannot quietly widen past what this repository actually owns.

This file is not the authority on its own wording: `scripts/check_repo_hygiene.py`
pins the paragraph's digest, so changing the text here alone fails the gate, and
changing it here *and* in `README.md` together still fails. Revising it takes a
deliberate change to the pinned digest as well -- which is what makes it a boundary
agreed between three repositories rather than a sentence any one of them can edit.

<!-- canonical:start -->
`engrava-integrations` owns the framework-interface seam: library adapters implementing a framework's own memory interface (LangGraph `BaseStore`, Google ADK `BaseMemoryService`, OpenAI Agents SDK `Session`, CrewAI, LlamaIndex). `engrava-plugins` owns the harness seam: installable bundles for agent hosts. `engrava-mcp` owns the tool seam.
<!-- canonical:end -->
