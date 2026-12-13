"""No adapter write mutex -- a structural regression lint, by allowlist.

A timing test cannot tell an adapter mutex from the core's own lock, because
every adapter path already waits on the core's lock too. This lint is not a
general proof either -- waiting on another call's future serializes without
any lock, and no static check catches every such dependency -- so it catches
the common forms, and the rest is left to review of every adapter change and
to the behavioural tests (the core's own contention error surfacing
unchanged; the slow-step comparison against an adapter-free baseline). It
stays an allowlist, not a blocklist: each lock shape a blocklist leaves off
is a way through. It scans the adapter's whole source and accepts only what
the lifecycle needs:

1. every name imported from, and every attribute read on, ``threading``,
   ``asyncio``, ``multiprocessing`` and ``concurrent.futures`` is on an
   explicit allowlist -- and a module itself is never used other than to
   read an attribute from it;
2. every synchronization primitive on that allowlist -- the lock, the
   condition, both kinds of event, the future -- is constructed only at its
   own known sites, each exactly once, and otherwise referenced only in
   type annotations; nothing obtains one dynamically either;
3. every ``with`` statement's context expression is one of the lifecycle
   lock's two literal names;
4. neither name is ever assigned to anything else or used any other way --
   no alias, no argument, no ``acquire()``/``release()``; the condition is
   only ever waited on or notified inside its own ``with`` block;
5. inside such a block there is no ``await`` and no call other than the few
   the lifecycle bookkeeping makes -- so no submission and no store call.

Each rule is shown to fail against a deliberate violation below.
"""

from __future__ import annotations

import ast
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import pytest

import engrava_integrations

_ALLOWED_NAMES: dict[str, frozenset[str]] = {
    "threading": frozenset({"Condition", "Event", "Lock", "Thread", "current_thread"}),
    "asyncio": frozenset(
        {
            "AbstractEventLoop",
            "CancelledError",
            "Event",
            "Runner",
            "Task",
            "get_running_loop",
            "wrap_future",
        }
    ),
    "concurrent.futures": frozenset({"Future", "InvalidStateError"}),
    "multiprocessing": frozenset(),
}
#: Every synchronization primitive the allowlist admits, and the only sites
#: that may construct it: (enclosing function, assignment target).
_PINNED_SITES: dict[tuple[str, str], frozenset[tuple[str, str]]] = {
    ("threading", "Lock"): frozenset({("__init__", "self._state_lock")}),
    ("threading", "Condition"): frozenset({("__init__", "self._drain_cv")}),
    ("threading", "Event"): frozenset({("__init__", "self.done"), ("start", "ready")}),
    ("asyncio", "Event"): frozenset({("__init__", "self._shutdown_signal")}),
    ("concurrent.futures", "Future"): frozenset({("_track_and_submit", "fut")}),
}
#: Calls that would obtain a primitive without naming it where the scan looks.
_DYNAMIC_ACQUISITION_CALLS = frozenset({"create_future", "__import__", "import_module"})
#: The lifecycle lock's two names, and the constructor each must be defined by.
_LOCK_DEFINITIONS: dict[tuple[str, str], str] = {
    ("threading", "Lock"): "_state_lock",
    ("threading", "Condition"): "_drain_cv",
}
_LIFECYCLE_LOCK_NAMES = frozenset(_LOCK_DEFINITIONS.values())
#: The only calls a guarded block may make: (receiver attribute on self, method).
_CALLS_ALLOWED_UNDER_THE_LOCK = frozenset(
    {
        ("_in_flight", "add"),
        ("_in_flight", "discard"),
        ("_drain_cv", "wait"),
        ("_drain_cv", "notify_all"),
    }
)
_CONDITION_METHODS = frozenset({"wait", "notify_all"})


def _is_self_attribute(node: ast.AST, names: frozenset[str]) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and node.attr in names
    )


@dataclass
class _FileScan:
    path: Path
    tree: ast.Module
    #: local name -> watched module it is bound to ("import threading as t")
    module_aliases: dict[str, str] = field(default_factory=dict)
    #: local name -> (watched module, imported name) ("from threading import Lock")
    imported_names: dict[str, tuple[str, str]] = field(default_factory=dict)
    parents: dict[ast.AST, ast.AST] = field(default_factory=dict)
    #: every node that is part of a type annotation
    in_annotation: set[ast.AST] = field(default_factory=set)


def _annotation_roots(tree: ast.Module) -> list[ast.AST]:
    roots: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None:
            roots.append(node.returns)
        elif isinstance(node, (ast.arg, ast.AnnAssign)) and node.annotation is not None:
            roots.append(node.annotation)
    return roots


def _scan(path: Path) -> _FileScan:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    scan = _FileScan(path=path, tree=tree)
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            scan.parents[child] = parent
    for root in _annotation_roots(tree):
        scan.in_annotation.update(ast.walk(root))
    return scan


def _enclosing_function(scan: _FileScan, node: ast.AST) -> str | None:
    current = scan.parents.get(node)
    while current is not None:
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return current.name
        current = scan.parents.get(current)
    return None


def _where(scan: _FileScan, node: ast.AST) -> str:
    return f"{scan.path.name}:{getattr(node, 'lineno', '?')}"


_WATCHED_ROOTS = frozenset({"threading", "asyncio", "multiprocessing", "concurrent"})


def _record_import(scan: _FileScan, node: ast.Import, violations: list[str]) -> None:
    for alias in node.names:
        root = alias.name.split(".")[0]
        if root not in _WATCHED_ROOTS:
            continue
        if root == "multiprocessing":
            violations.append(f"{_where(scan, node)}: imports multiprocessing")
        # "import a.b" binds "a"; "import a.b as c" binds "c" to "a.b".
        if alias.asname is None:
            scan.module_aliases[root] = root
        else:
            scan.module_aliases[alias.asname] = alias.name


def _record_import_from(scan: _FileScan, node: ast.ImportFrom, violations: list[str]) -> None:
    module = node.module or ""
    if module == "concurrent":
        for alias in node.names:
            scan.module_aliases[alias.asname or alias.name] = f"concurrent.{alias.name}"
        return
    if module.split(".")[0] not in _WATCHED_ROOTS:
        return
    allowed = _ALLOWED_NAMES.get(module, frozenset())
    for alias in node.names:
        if alias.name not in allowed:
            violations.append(
                f"{_where(scan, node)}: imports {module}.{alias.name}, "
                "which is not on the allowlist"
            )
        scan.imported_names[alias.asname or alias.name] = (module, alias.name)


def _check_imports(scan: _FileScan, violations: list[str]) -> None:
    for node in ast.walk(scan.tree):
        if isinstance(node, ast.Import):
            _record_import(scan, node, violations)
        elif isinstance(node, ast.ImportFrom):
            _record_import_from(scan, node, violations)


def _resolve_module_attribute(scan: _FileScan, node: ast.Attribute) -> tuple[str, str] | None:
    """Map ``threading.X``, ``concurrent.futures.X`` or ``alias.X`` to (module, X), if watched."""
    value = node.value
    if isinstance(value, ast.Name) and value.id in scan.module_aliases:
        module = scan.module_aliases[value.id]
        if module == "concurrent" and node.attr == "futures":
            return None  # the package step of "concurrent.futures.X", resolved one level up
        return module, node.attr
    if (
        isinstance(value, ast.Attribute)
        and value.attr == "futures"
        and isinstance(value.value, ast.Name)
        and scan.module_aliases.get(value.value.id) == "concurrent"
    ):
        return "concurrent.futures", node.attr
    return None


def _check_attribute_reads_and_bare_modules(scan: _FileScan, violations: list[str]) -> None:
    for node in ast.walk(scan.tree):
        if isinstance(node, ast.Attribute):
            resolved = _resolve_module_attribute(scan, node)
            if resolved is not None and resolved[1] not in _ALLOWED_NAMES.get(
                resolved[0], frozenset()
            ):
                violations.append(
                    f"{_where(scan, node)}: reads {resolved[0]}.{resolved[1]}, "
                    "which is not on the allowlist"
                )
        elif isinstance(node, ast.Name) and node.id in scan.module_aliases:
            parent = scan.parents.get(node)
            if not (isinstance(parent, ast.Attribute) and parent.value is node):
                violations.append(
                    f"{_where(scan, node)}: uses module {scan.module_aliases[node.id]} "
                    "other than to read an attribute from it"
                )


def _primitive_reference(scan: _FileScan, node: ast.AST) -> tuple[str, str] | None:
    """The pinned primitive ``node`` names, as (module, name), if it names one."""
    if isinstance(node, ast.Attribute):
        resolved = _resolve_module_attribute(scan, node)
        if resolved in _PINNED_SITES:
            return resolved
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        imported = scan.imported_names.get(node.id)
        if imported in _PINNED_SITES:
            return imported
    return None


def _construction_site(scan: _FileScan, reference: ast.AST) -> tuple[str, str] | None:
    """(enclosing function, target) if ``reference`` is called and assigned to one target."""
    call = scan.parents.get(reference)
    if not (isinstance(call, ast.Call) and call.func is reference):
        return None
    assign = scan.parents.get(call)
    if isinstance(assign, ast.Assign) and len(assign.targets) == 1:
        target = assign.targets[0]
    elif isinstance(assign, ast.AnnAssign) and assign.value is call:
        target = assign.target
    else:
        return None
    function = _enclosing_function(scan, assign)
    return (function or "<module>", ast.unparse(target))


def _check_pinned_constructions(scans: list[_FileScan], violations: list[str]) -> None:
    seen: dict[tuple[tuple[str, str], tuple[str, str]], int] = {}
    for scan in scans:
        for node in ast.walk(scan.tree):
            primitive = _primitive_reference(scan, node)
            if primitive is None or node in scan.in_annotation:
                continue
            site = _construction_site(scan, node)
            if site in _PINNED_SITES[primitive]:
                seen[primitive, site] = seen.get((primitive, site), 0) + 1
            else:
                violations.append(
                    f"{_where(scan, node)}: {primitive[0]}.{primitive[1]} referenced other "
                    "than at its pinned construction sites"
                )
    for primitive, sites in _PINNED_SITES.items():
        for site in sites:
            count = seen.get((primitive, site), 0)
            if count != 1:
                violations.append(
                    f"{primitive[0]}.{primitive[1]} constructed {count} times at {site}, not once"
                )


def _check_dynamic_acquisition(scan: _FileScan, violations: list[str]) -> None:
    for node in ast.walk(scan.tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name in _DYNAMIC_ACQUISITION_CALLS:
            violations.append(f"{_where(scan, node)}: obtains a primitive dynamically ({name})")


def _enclosing_lock_blocks(scan: _FileScan, node: ast.AST) -> list[ast.With]:
    blocks = []
    current = scan.parents.get(node)
    while current is not None:
        if isinstance(current, ast.With) and any(
            _is_self_attribute(item.context_expr, _LIFECYCLE_LOCK_NAMES) for item in current.items
        ):
            blocks.append(current)
        current = scan.parents.get(current)
    return blocks


def _lifecycle_name_use_is_allowed(scan: _FileScan, node: ast.Attribute) -> bool:
    parent = scan.parents.get(node)
    if not (isinstance(node.value, ast.Name) and node.value.id == "self"):
        return False
    # The definition's own target.
    if isinstance(parent, ast.Assign) and parent.targets == [node]:
        call = parent.value
        return isinstance(call, ast.Call) and _primitive_reference(scan, call.func) == next(
            key for key, name in _LOCK_DEFINITIONS.items() if name == node.attr
        )
    # A with item's context expression.
    if isinstance(parent, ast.withitem) and parent.context_expr is node:
        return parent.optional_vars is None
    # The lock, handed to the condition's own constructor at its definition.
    if isinstance(parent, ast.Call) and node in parent.args and node.attr == "_state_lock":
        return _primitive_reference(scan, parent.func) == ("threading", "Condition")
    # The condition waited on or notified, inside its own with block.
    if (
        node.attr == "_drain_cv"
        and isinstance(parent, ast.Attribute)
        and parent.attr in _CONDITION_METHODS
    ):
        call_node = scan.parents.get(parent)
        return (
            isinstance(call_node, ast.Call)
            and call_node.func is parent
            and bool(_enclosing_lock_blocks(scan, call_node))
        )
    return False


def _check_lifecycle_names(scan: _FileScan, violations: list[str]) -> None:
    for node in ast.walk(scan.tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr in _LIFECYCLE_LOCK_NAMES
            and not _lifecycle_name_use_is_allowed(scan, node)
        ):
            violations.append(
                f"{_where(scan, node)}: {ast.unparse(node)} used other than to define, "
                "enter, or wait on/notify the lifecycle lock"
            )
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            value = node.value
            if value is not None and _is_self_attribute(value, _LIFECYCLE_LOCK_NAMES):
                violations.append(f"{_where(scan, node)}: aliases the lifecycle lock")


def _is_allowed_call_under_the_lock(call: ast.Call) -> bool:
    func = call.func
    if not isinstance(func, ast.Attribute):
        return False
    receiver = func.value
    return (
        isinstance(receiver, ast.Attribute)
        and isinstance(receiver.value, ast.Name)
        and receiver.value.id == "self"
        and (receiver.attr, func.attr) in _CALLS_ALLOWED_UNDER_THE_LOCK
    )


def _check_with_statements(scan: _FileScan, violations: list[str]) -> None:
    for node in ast.walk(scan.tree):
        if not isinstance(node, ast.With):
            continue
        for item in node.items:
            if not _is_self_attribute(item.context_expr, _LIFECYCLE_LOCK_NAMES):
                violations.append(
                    f"{_where(scan, node)}: with {ast.unparse(item.context_expr)} -- the only "
                    "with statements allowed enter the lifecycle lock by its literal name"
                )
                continue
            for inner in (descendant for stmt in node.body for descendant in ast.walk(stmt)):
                if isinstance(inner, (ast.Await, ast.AsyncWith, ast.AsyncFor)):
                    violations.append(f"{_where(scan, inner)}: awaits under the lifecycle lock")
                elif isinstance(inner, ast.Call) and not _is_allowed_call_under_the_lock(inner):
                    violations.append(
                        f"{_where(scan, inner)}: calls {ast.unparse(inner.func)} under the "
                        "lifecycle lock"
                    )


def find_violations(src_root: Path) -> list[str]:
    """Every way the adapter source at ``src_root`` departs from the allowlist."""
    scans = [_scan(path) for path in sorted(src_root.rglob("*.py"))]
    violations: list[str] = []
    for scan in scans:
        _check_imports(scan, violations)
        _check_attribute_reads_and_bare_modules(scan, violations)
        _check_dynamic_acquisition(scan, violations)
        _check_lifecycle_names(scan, violations)
        _check_with_statements(scan, violations)
    _check_pinned_constructions(scans, violations)
    return violations


def _real_src_root() -> Path:
    return Path(engrava_integrations.__file__).parent


def test_the_adapter_source_holds_to_the_allowlist() -> None:
    assert find_violations(_real_src_root()) == []


def test_the_lifecycle_lock_is_actually_defined_and_entered() -> None:
    """Guard against a scan that passes because it no longer sees what it checks."""
    bridge = (_real_src_root() / "_bridge.py").read_text(encoding="utf-8")
    assert "self._state_lock = threading.Lock()" in bridge
    assert "self._drain_cv = threading.Condition(self._state_lock)" in bridge
    assert "with self._state_lock:" in bridge
    assert "with self._drain_cv:" in bridge


_STORE_CALL_UNDER_AN_ALIAS = """
class Mutant:
    async def write(self, core):
        lifecycle_lock = self._state_lock
        with lifecycle_lock:
            await core.bulk_store([])
"""

_MANUAL_ACQUIRE_RELEASE = """
class Mutant:
    async def write(self, core):
        self._state_lock.acquire()
        try:
            await core.bulk_store([])
        finally:
            self._state_lock.release()
"""

_STORE_CALL_UNDER_THE_LITERAL_LOCK = """
class Mutant:
    def write(self, core):
        with self._state_lock:
            core.close()
"""

_EVENT_GATE = """
import asyncio


class Mutant:
    async def write(self, core):
        self._gate = asyncio.Event()
        await self._gate.wait()
        await core.bulk_store([])
"""

_FUTURE_CHAIN = """
import asyncio
from concurrent.futures import Future


class Mutant:
    async def write(self, core):
        previous, self._last = self._last, Future()
        await asyncio.wrap_future(previous)
        await core.bulk_store([])
        self._last.set_result(None)
"""

_AWAIT_UNDER_THE_LITERAL_LOCK = """
class Mutant:
    async def write(self, core):
        with self._state_lock:
            await core.bulk_store([])
"""


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        pytest.param(
            "import threading\n\nGATE = threading.Barrier(1)\n",
            "threading.Barrier, which is not on the allowlist",
            id="barrier",
        ),
        pytest.param(
            "import asyncio\n\nmake_lock = asyncio.Lock\nEXTRA = make_lock()\n",
            "asyncio.Lock, which is not on the allowlist",
            id="alias-by-assignment-of-a-forbidden-constructor",
        ),
        pytest.param(
            "import threading\n\nmake_lock = threading.Lock\nEXTRA = make_lock()\n",
            "threading.Lock referenced other than at its pinned construction sites",
            id="alias-by-assignment-of-an-allowed-constructor",
        ),
        pytest.param(
            _STORE_CALL_UNDER_AN_ALIAS,
            "aliases the lifecycle lock",
            id="lock-alias-held-across-a-store-call",
        ),
        pytest.param(
            _MANUAL_ACQUIRE_RELEASE,
            "self._state_lock used other than to define",
            id="manual-acquire-release",
        ),
        pytest.param(
            "from threading import Semaphore\n\nGATE = Semaphore(1)\n",
            "imports threading.Semaphore",
            id="imported-semaphore",
        ),
        pytest.param(
            "import multiprocessing\n",
            "imports multiprocessing",
            id="multiprocessing",
        ),
        pytest.param(
            "import threading\n\nt = threading\nGATE = t.Lock()\n",
            "uses module threading other than to read an attribute",
            id="module-alias",
        ),
        pytest.param(
            "import threading\n\nclass Mutant:\n    def __init__(self):\n"
            "        self._state_lock = threading.Lock()\n",
            "constructed 2 times at ('__init__', 'self._state_lock')",
            id="second-lock-under-the-same-name",
        ),
        pytest.param(
            _STORE_CALL_UNDER_THE_LITERAL_LOCK,
            "calls core.close under the lifecycle lock",
            id="store-call-under-the-literal-lock",
        ),
        pytest.param(
            _AWAIT_UNDER_THE_LITERAL_LOCK,
            "awaits under the lifecycle lock",
            id="await-under-the-literal-lock",
        ),
        pytest.param(
            "import contextlib\n\ndef f():\n    with contextlib.nullcontext():\n        pass\n",
            "with contextlib.nullcontext()",
            id="other-with-statement",
        ),
        pytest.param(
            _EVENT_GATE,
            "asyncio.Event referenced other than at its pinned construction sites",
            id="event-used-as-a-write-gate",
        ),
        pytest.param(
            _FUTURE_CHAIN,
            "concurrent.futures.Future referenced other than at its pinned construction sites",
            id="future-chain-serializing-writes",
        ),
        pytest.param(
            "import asyncio\n\nasync def f():\n"
            "    return asyncio.get_running_loop().create_future()\n",
            "obtains a primitive dynamically (create_future)",
            id="loop-created-future",
        ),
        pytest.param(
            "def f():\n    return __import__('threading').Semaphore(1)\n",
            "obtains a primitive dynamically (__import__)",
            id="dynamic-import",
        ),
    ],
)
def test_each_rule_fails_against_a_deliberate_violation(
    tmp_path: Path, mutation: str, expected: str
) -> None:
    """The real tree, plus one module carrying the violation, must not pass the scan."""
    mutated_root = tmp_path / "engrava_integrations"
    shutil.copytree(_real_src_root(), mutated_root)
    (mutated_root / "_mutation.py").write_text(mutation, encoding="utf-8")
    violations = find_violations(mutated_root)
    assert any(expected in violation for violation in violations), violations
