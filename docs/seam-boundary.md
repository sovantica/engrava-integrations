# Seam boundary

Engrava connects to other things through several seams, and each seam has one
owner. The paragraph between the two markers below is the canonical wording of
that split: it names the seam this repository owns and the neighbouring seams it
does not, one of which belongs to a repository that is not public yet.
`scripts/check_repo_hygiene.py` checks that `README.md` still carries it verbatim
(whitespace and blockquote markers aside), so a catch-all name like
"integrations" cannot quietly widen past what this repository actually owns.

This file is not the authority on its own wording: `scripts/check_repo_hygiene.py`
pins the paragraph's digest, so changing the text here alone fails the gate, and
changing it here *and* in `README.md` together still fails. Revising the boundary
takes a deliberate change to the pinned digest as well, which is what makes it a
decision and not a sentence anyone can edit in passing.

<!-- canonical:start -->
`engrava-integrations` owns the framework-interface seam: library adapters implementing a framework's own memory interface (LangGraph `BaseStore`, Google ADK `BaseMemoryService`, OpenAI Agents SDK `Session`, CrewAI, LlamaIndex). Installable bundles for agent hosts (the harness seam) are not part of this repository. `engrava-mcp` owns the tool seam.
<!-- canonical:end -->
