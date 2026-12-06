"""Public Session operation catalog (overlay merge + generated index sync).

Teaching prose lives in :mod:`buildml.explain.overlays` (human-authored, split
by domain). The machine-readable Session signature index lives in
``buildml/explain/generated/operation_index.json`` and is refreshed by
``python scripts/sync_teaching_surface.py --write``. That JSON is loaded
at catalog import, so the wheel must ship it
(``[tool.setuptools.package-data]`` / ``MANIFEST.in``). CI fails when
Session, catalog overlays, the index, or AI tool bindings diverge.

Missing overlay parameter rows are auto-filled from the generated Session
signature index so hand lists cannot silently omit public knobs (richer
descriptions remain editable in overlays).
"""

from __future__ import annotations

from ast import literal_eval
from dataclasses import replace
from typing import Any

from buildml.explain.overlays import _OPERATIONS
from buildml.explain.schemas import OperationSpec, ParameterSpec
from buildml.explain.sync import load_operation_index


def _parameter_from_index(item: dict[str, Any], authored: ParameterSpec | None) -> ParameterSpec:
    """Use the signature for required flags and defaults, with prose from the overlay."""
    required = bool(item["required"])
    default = item["default"]
    if default is not None:
        try:
            default = literal_eval(default)
        except (ValueError, SyntaxError):
            # Some defaults are named objects. Keep their signature spelling.
            pass
    if authored is not None:
        return replace(authored, required=required, default=default)
    return ParameterSpec(
        name=str(item["name"]),
        type_name=str(item.get("annotation") or "Any"),
        description="See the method reference for how to use this argument.",
        required=required,
        default=default,
    )


def _merge_index_parameters(spec: OperationSpec) -> OperationSpec:
    """Ensure every indexed Session parameter appears in the teaching catalog."""
    index = load_operation_index()
    entry = (index.get("operations") or {}).get(spec.name)
    if not entry:
        return spec
    documented = {item.name: item for item in spec.parameters}
    merged: list[ParameterSpec] = []
    for item in entry.get("parameters") or []:
        name = str(item["name"])
        if name in {"self", "cls"}:
            continue
        merged.append(_parameter_from_index(item, documented.get(name)))
    for name, item in documented.items():
        if name not in {entry.name for entry in merged}:
            merged.append(item)
    parameters = tuple(merged)
    return spec if parameters == spec.parameters else replace(spec, parameters=parameters)


_RAW_OPERATIONS: tuple[OperationSpec, ...] = _OPERATIONS
OPERATION_CATALOG: dict[str, OperationSpec] = {
    operation.name: _merge_index_parameters(operation) for operation in _RAW_OPERATIONS
}

if len(OPERATION_CATALOG) != len(_RAW_OPERATIONS):
    raise RuntimeError("Duplicate operation name in BuildML operation catalog")


def get_operation(name: str) -> OperationSpec:
    """Fetch the editorial contract for one public session operation.

    The specification is what every explanation surface reads from: the
    resolver, the beginner primer, the AI tool registry, and the docs build: so
    an unknown name is raised rather than defaulted. A silent miss would produce
    an explanation that describes nothing.

    Parameters
    ----------
    name:
        A session operation name, such as ``'split'`` or ``'fit_forecast'``.
        Also accepts facade forms ``'forecast.fit'`` /
        ``'session.forecast.fit'`` (resolved to the canonical flat catalog key).

    Returns
    -------
    ~buildml.explain.schemas.OperationSpec
        The catalog entry, with index-derived parameters already merged in.
        ``OperationSpec.name`` remains the canonical flat method name.

    Raises
    ------
    KeyError
        No catalog operation has that name.

    See Also
    --------
    list_operations : Every entry, in a stable order.
    """
    from buildml.session.facade_registry import resolve_operation_name

    canonical = resolve_operation_name(name)
    try:
        return OPERATION_CATALOG[canonical]
    except KeyError as exc:
        raise KeyError(f"Unknown Session operation: {name}") from exc


def list_operations() -> tuple[OperationSpec, ...]:
    """List every catalog entry in a stable order.

    Ordering is alphabetical rather than insertion-based so that generated
    artifacts: the operation index, the docs tables, the drift reports: do not
    churn when an overlay module is edited.

    Returns
    -------
    tuple of ~buildml.explain.schemas.OperationSpec
        All operations, sorted by name.
    """
    return tuple(OPERATION_CATALOG[name] for name in sorted(OPERATION_CATALOG))
