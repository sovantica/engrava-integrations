"""The adapter's own filter evaluator (frozen), matching ``InMemoryStore`` except where stated.

Applied in Python, after a candidate row has decoded: unlike the metadata
scope filters the other two adapters push down to Engrava's own
``MetadataFilter`` (equality and membership over fixed paths only), a
LangGraph ``SearchOp.filter`` is caller-shaped data -- arbitrary keys,
arbitrary nesting, six comparison operators -- so it is evaluated directly
against each candidate's own decoded value instead.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

#: The only operator keys this evaluator recognizes, exactly as
#: ``InMemoryStore`` does.
_ORDERING_OPERATORS = ("$gt", "$gte", "$lt", "$lte")
OPERATORS: frozenset[str] = frozenset(("$eq", "$ne", *_ORDERING_OPERATORS))


def _is_operator_mapping(value: Mapping[str, Any]) -> bool:
    return any(isinstance(key, str) and key.startswith("$") for key in value)


def _as_float(value: object) -> float | None:
    """Convert ``value`` for an ordering comparison, or ``None`` if it cannot be.

    Numeric strings convert (``float("3")``), matching ``InMemoryStore``.
    Unlike ``InMemoryStore``, a ``bool`` never satisfies an ordering
    operator -- it is excluded here even though ``float(True) == 1.0``
    would otherwise succeed.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        # OverflowError: an admitted int so large float() cannot represent
        # it (e.g. 10**400) -- not convertible for ordering, same as a
        # non-numeric value, not a crash.
        return None


_ORDERING_COMPARATORS: dict[str, Callable[[float, float], bool]] = {
    "$gt": lambda left, right: left > right,
    "$gte": lambda left, right: left >= right,
    "$lt": lambda left, right: left < right,
    "$lte": lambda left, right: left <= right,
}


def _apply_ordering_operator(item_value: object, operator: str, operand: object) -> bool:
    left = _as_float(item_value)
    right = _as_float(operand)
    if left is None or right is None:
        # Difference from InMemoryStore: a missing/None/non-numeric
        # field under an ordering operator does not match, rather than
        # raising.
        return False
    return _ORDERING_COMPARATORS[operator](left, right)


def _apply_operator(item_value: object, operator: str, operand: object) -> bool:
    if operator == "$eq":
        return item_value == operand
    if operator == "$ne":
        return item_value != operand
    return _apply_ordering_operator(item_value, operator, operand)


def _compare(item_value: object, filter_value: object) -> bool:
    """Compare one item value against one filter value, recursively."""
    if isinstance(filter_value, dict):
        if _is_operator_mapping(filter_value):
            return all(
                _apply_operator(item_value, operator, operand)
                for operator, operand in filter_value.items()
            )
        if not isinstance(item_value, dict):
            return False
        # A missing nested key reads as None, exactly like InMemoryStore's
        # own `_compare_values(item_value.get(k), v)` -- not "never
        # matches": `{"x": None}` against a missing (or explicitly
        # null) "x" must still match.
        return all(_compare(item_value.get(key), nested) for key, nested in filter_value.items())
    if isinstance(filter_value, (list, tuple)):
        if not isinstance(item_value, (list, tuple)) or len(item_value) != len(filter_value):
            return False
        # strict=False, exactly like InMemoryStore's own _compare_values
        # (zip(item_value, filter_value, strict=False)) -- not merely
        # "equivalent because len() already matched": a list/tuple
        # subclass whose own __len__ disagrees with its real iteration
        # count passes the len() check above, then makes strict=True's
        # own iteration-count verification raise ValueError, crashing
        # the whole comparison instead of silently matching however many
        # elements actually align, which is what the real oracle does.
        return all(
            _compare(item_element, filter_element)
            for item_element, filter_element in zip(item_value, filter_value, strict=False)
        )
    # Anything else -- including a non-dict Mapping -- is plain equality,
    # exactly as InMemoryStore's own `isinstance(filter_value, dict)` check
    # (not an abc.Mapping check) treats it.
    return item_value == filter_value


def matches(value: Mapping[str, object], filter_: Mapping[str, object] | None) -> bool:
    """Return whether ``value`` matches ``filter_`` (an AND over its top-level keys).

    A missing top-level key reads as ``None``. ``filter_=None`` or an
    empty mapping matches everything.
    """
    if not filter_:
        return True
    return all(_compare(value.get(key), filter_value) for key, filter_value in filter_.items())


def validate_filter_domain(filter_: object) -> bool:
    """Return whether ``filter_`` is a filter this evaluator accepts.

    ``None`` is accepted (no filter). Otherwise ``filter_`` must be a
    mapping with ``str`` keys; nested operator mappings must use only the
    six recognized operator keys.
    """
    if filter_ is None:
        return True
    if not isinstance(filter_, Mapping):
        return False
    return all(isinstance(key, str) for key in filter_)


def _is_wildcard(label: str) -> bool:
    return label == "*"


def namespace_matches_condition(
    namespace: Sequence[str], *, match_type: str, path: Sequence[str]
) -> bool:
    """Return whether ``namespace`` satisfies one ``MatchCondition`` (prefix or suffix).

    Mirrors ``InMemoryStore``'s own matcher: shorter than ``path`` never
    matches; ``"*"`` matches any one label at that position.
    """
    if len(namespace) < len(path):
        return False
    if match_type == "prefix":
        return all(_is_wildcard(p) or n == p for n, p in zip(namespace, path, strict=False))
    # "suffix"
    return all(
        _is_wildcard(p) or n == p for n, p in zip(reversed(namespace), reversed(path), strict=False)
    )
