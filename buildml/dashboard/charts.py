"""Publication-oriented Plotly figure builders for the EDA app."""

from __future__ import annotations

import io
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal

from buildml.core.errors import MissingExtraError
from buildml.dashboard.serialize import flagged_column_names
from buildml.eda.industry_tokens import INDUSTRY_CHART_DARK, INDUSTRY_CHART_LIGHT

ThemeName = Literal["light", "dark"]

# Industry steel palette shared with Static EDA / Industry App tokens.
_PALETTE_LIGHT: dict[str, Any] = dict(INDUSTRY_CHART_LIGHT)
_PALETTE_DARK: dict[str, Any] = dict(INDUSTRY_CHART_DARK)

_PALETTES: dict[str, dict[str, Any]] = {"light": _PALETTE_LIGHT, "dark": _PALETTE_DARK}
_ACTIVE_PALETTE: ContextVar[dict[str, Any]] = ContextVar("dashboard_chart_palette", default=_PALETTE_LIGHT)

# Full EDA figure spine for the Command Cockpit readiness sheet. Order follows
# analyzer families (quality → univariate → relationships → multivariate →
# target/drift → outliers). Charts without data are filtered per report by
# :func:`charts_for_cockpit_report`.
_COCKPIT_CHART_CANDIDATES: list[str] = [
    "severity_map",
    "missing_rates",
    "role_summary",
    "skew_profile",
    "quartile_spread",
    "normality_flags",
    "cardinality_entropy",
    "mi_vs_target",
    "correlation_heatmap",
    "spearman_heatmap",
    "cramers_v_bars",
    "vif_bars",
    "pca_variance",
    "target_balance",
    "drift_flags",
    "outlier_rates",
    "outlier_bounds",
    "zscore_outlier_rates",
    "multivariate_anomaly",
]

DOMAIN_CHART_IDS: dict[str, list[str]] = {
    "cockpit": list(_COCKPIT_CHART_CANDIDATES),
    "quality": ["missing_rates", "role_summary"],
    "features": [
        "skew_profile",
        "quartile_spread",
        "normality_flags",
        "cardinality_entropy",
    ],
    "relationships": [
        "mi_vs_target",
        "correlation_heatmap",
        "spearman_heatmap",
        "cramers_v_bars",
    ],
    "multivariate": ["vif_bars", "pca_variance", "correlation_heatmap", "spearman_heatmap"],
    "target": ["target_balance", "drift_flags"],
    "outliers": [
        "outlier_rates",
        "outlier_bounds",
        "zscore_outlier_rates",
        "multivariate_anomaly",
    ],
    "visuals": list(_COCKPIT_CHART_CANDIDATES),
    "briefing": [
        "severity_map",
        "missing_rates",
        "target_balance",
        "mi_vs_target",
        "outlier_rates",
        "correlation_heatmap",
        "spearman_heatmap",
        "vif_bars",
        "pca_variance",
        "drift_flags",
        "multivariate_anomaly",
    ],
}


def charts_for_domain(domain_key: str) -> list[str]:
    """Look up which charts belong on a board.

    The board-to-chart mapping lives in one table, so the web studio, the
    offline export, and the PDF briefing all show the same charts on the same
    board. Three separate lists would eventually disagree.

    Parameters
    ----------
    domain_key:
        The board key, from :mod:`buildml.dashboard.domains`.

    Returns
    -------
    list of str
        Chart ids in display order. Empty for an unknown key, which lets a board
        exist before its charts do.

    Notes
    -----
    **A fresh list every call**, so a caller can reorder or filter it without
    editing the registry.

    **A chart can appear on several boards.** Correlation heatmaps show up under
    both relationships and multivariate, because both questions want them.

    Examples
    --------
    >>> from buildml.dashboard.charts import charts_for_domain
    >>> isinstance(charts_for_domain("quality"), list)
    True
    >>> charts_for_domain("no-such-board")
    []

    See Also
    --------
    build_chart_figures : Rendering them.
    charts_for_cockpit_report : Cockpit list filtered to non-empty data.
    """
    return list(DOMAIN_CHART_IDS.get(domain_key, []))


def chart_has_report_data(chart_id: str, report: dict[str, Any]) -> bool:
    """Return whether *chart_id* would render a non-empty figure for *report*.

    Used to omit placeholders without analysis data from the readiness sheet while still
    keeping the full candidate list for boards that want explicit empty states.
    """
    overview = report.get("overview") or {}
    quality = report.get("quality") or {}
    bivariate = report.get("bivariate") or {}
    multivariate = report.get("multivariate") or {}
    target = report.get("target") or {}
    drift = report.get("drift") or {}
    outliers = report.get("outliers") or {}
    univariate = report.get("univariate") or {}
    profiles = univariate.get("per_column") or {}
    findings = report.get("findings") or []

    checks: dict[str, bool] = {
        "severity_map": bool(findings),
        "missing_rates": bool(
            any(float(v or 0) > 0 for v in (quality.get("missing_rate_by_column") or {}).values())
        ),
        "role_summary": bool(overview.get("roles") or overview.get("eligible_feature_columns")),
        "skew_profile": any(
            isinstance(p, dict) and p.get("skew") is not None for p in profiles.values()
        ),
        "quartile_spread": bool(univariate.get("numeric_describe") or profiles),
        "normality_flags": any(
            isinstance(p, dict) and p.get("normality_pvalue") is not None for p in profiles.values()
        ),
        "cardinality_entropy": bool(
            univariate.get("categorical_uniques")
            or any(
                isinstance(p, dict) and p.get("n_unique") is not None for p in profiles.values()
            )
        ),
        "mi_vs_target": bool(bivariate.get("mutual_information_vs_target")),
        "correlation_heatmap": bool(bivariate.get("pearson")),
        "spearman_heatmap": bool(bivariate.get("spearman")),
        "cramers_v_bars": bool(bivariate.get("categorical_pairs")),
        "vif_bars": bool(multivariate.get("vif")),
        "pca_variance": bool((multivariate.get("pca") or {}).get("explained_variance_ratio")),
        "target_balance": bool((target.get("summary") or {}).get("class_counts")),
        "drift_flags": bool(drift.get("available")),
        "outlier_rates": bool(outliers.get("per_column")),
        "outlier_bounds": bool(outliers.get("per_column")),
        "zscore_outlier_rates": bool(outliers.get("per_column")),
        "multivariate_anomaly": bool(outliers.get("multivariate")),
    }
    return bool(checks.get(chart_id, False))


def charts_for_cockpit_report(report: dict[str, Any]) -> list[str]:
    """Cockpit figure ids that have real data for this session (only analyses with available data)."""
    return [
        chart_id
        for chart_id in _COCKPIT_CHART_CANDIDATES
        if chart_has_report_data(chart_id, report)
    ]


@contextmanager
def theme_palette(theme: ThemeName | str = "light") -> Iterator[dict[str, Any]]:
    """Set the chart palette for the current rendering context.

    Plotly figures bake their colours in at construction, so the palette has to
    be active while the figures are built rather than when they are displayed.
    A context manager makes that lifetime explicit and guarantees the previous
    palette is restored even if building raises.

    Parameters
    ----------
    theme:
        ``'light'`` or ``'dark'``. An unrecognised name falls back to light
        rather than raising, so a typo produces a readable chart.

    Yields
    ------
    dict
        The active palette, for a caller that needs a colour outside the chart
        builders.

    Notes
    -----
    Concurrent renders keep separate palettes. A nested rendering context
    restores the outer palette when it exits.

    Examples
    --------
    Build charts from a complete EDA example::

        # Install first: pip install "buildml[dashboard]"
        import pandas as pd
        from buildml import Session

        frame = pd.DataFrame({'age': list(range(20, 60)), 'income': list(range(40, 80)),
                              'approved': [0, 1] * 20})
        session = Session.ingest(frame).set_roles({'age': 'feature', 'income': 'feature', 'approved': 'target'})
        session.split(test_size=0.2, stratify=True, random_state=0)
        from buildml.dashboard.charts import build_chart_figures

        report = session.eda()
        figures = build_chart_figures(report.to_dict(), theme='dark')
        print(len(figures))




    See Also
    --------
    build_chart_figures : The usual caller, which handles this for you.
    """
    palette = _PALETTES.get(str(theme), _PALETTE_LIGHT)
    previous = _ACTIVE_PALETTE.set(palette)
    try:
        yield palette
    finally:
        _ACTIVE_PALETTE.reset(previous)


def _color(name: str) -> Any:
    return _ACTIVE_PALETTE.get()[name]


def _require_plotly():
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise MissingExtraError("dashboard", "EDA dashboard charts") from exc
    return go, make_subplots


def _layout(fig: Any, *, title: str, height: int = 420) -> Any:
    fig.update_layout(
        title={
            "text": title,
            "x": 0.01,
            "xanchor": "left",
            "font": {"size": 16, "color": _color("ink")},
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, Helvetica Neue, system-ui, sans-serif", "color": _color("ink")},
        # Generous margins + automargin keep tick/bar labels from clipping
        # into neighboring lanes on narrow studio cards.
        margin={"l": 72, "r": 48, "t": 64, "b": 72},
        height=height,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        colorway=_color("series"),
        hoverlabel={
            "bgcolor": _color("hover_bg"),
            "font": {"size": 12, "color": _color("hover_ink")},
            "bordercolor": _color("grid"),
        },
        meta={"buildml_theme": "dark" if _ACTIVE_PALETTE.get() is _PALETTE_DARK else "light"},
        uniformtext={"minsize": 10, "mode": "hide"},
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=_color("grid"),
        zeroline=False,
        automargin=True,
        tickfont={"color": _color("ink"), "size": 11},
        title_font={"color": _color("ink")},
        linecolor=_color("grid"),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=_color("grid"),
        zeroline=False,
        automargin=True,
        tickfont={"color": _color("ink"), "size": 11},
        title_font={"color": _color("ink")},
        linecolor=_color("grid"),
    )
    return fig


def _label_margin(labels: list[str] | tuple[str, ...], *, base: int = 88, per_char: int = 7) -> int:
    """Left margin wide enough for the longest category tick."""
    if not labels:
        return base
    longest = max(len(str(label)) for label in labels)
    return int(min(220, max(base, 28 + longest * per_char)))


def _short_ticks(labels: list[str] | tuple[str, ...]) -> list[str]:
    """Keep full category values in the trace and abbreviate only the ticks."""
    return [
        label if len(label) <= 16 else f"{label[:10]}… [{index}]"
        for index, label in enumerate(labels, 1)
    ]


def _finish_hbar(
    fig: Any,
    *,
    labels: list[str] | tuple[str, ...],
    values: list[float] | tuple[float, ...] | None = None,
    title: str,
    height_per: int = 28,
    base_height: int = 140,
    xmin: float = 0.0,
    xmax: float | None = None,
    pad_ratio: float = 0.18,
    has_outside_text: bool = False,
) -> Any:
    """Collision-safe finish for horizontal bar charts."""
    n = max(len(labels), 1)
    height = max(360, height_per * n + base_height)
    short_ticks = _short_ticks(labels)
    left = _label_margin(short_ticks)
    right = 64 if has_outside_text else 40
    if values:
        peak = max(float(v) for v in values)
        if xmax is None:
            xmax = peak * (1.0 + pad_ratio) if peak > 0 else 1.0
        elif has_outside_text and peak > 0:
            xmax = max(float(xmax), peak * (1.0 + pad_ratio))
    _layout(fig, title=title, height=height)
    fig.update_layout(margin={"l": left, "r": right, "t": 64, "b": 72})
    fig.update_yaxes(
        autorange="reversed",
        automargin=True,
        tickfont={"size": 11},
        tickvals=list(labels),
        ticktext=short_ticks,
    )
    if xmax is not None:
        fig.update_xaxes(range=[xmin, xmax], automargin=True)
    return fig


def _footnote(fig: Any, text: str, *, y: float = -0.22) -> None:
    fig.add_annotation(
        name="buildml-footnote",
        text=text,
        xref="paper",
        yref="paper",
        x=0,
        y=y,
        showarrow=False,
        font={"size": 11, "color": _color("annotation")},
        align="left",
    )


def build_chart_figures(
    report: dict[str, Any],
    *,
    theme: ThemeName | str = "light",
) -> dict[str, Any]:
    """Build every dashboard chart from the report, in one theme.

    Renders the full catalogue in a single pass, all under one palette, so the
    set is visually consistent. Each chart reads only the report sections it
    needs and produces an empty-state figure when they are absent: a chart that
    says "no drift analysis was run" rather than a hole in the layout.

    Parameters
    ----------
    report:
        The report as a dict, from
        :meth:`~buildml.eda.report.EDAReport.to_dict`.
    theme:
        ``'light'`` or ``'dark'``.

    Returns
    -------
    dict
        Plotly ``Figure`` objects by chart id. Every id in the catalogue is
        present, including the ones that rendered as empty states.

    Raises
    ------
    MissingExtraError
        If Plotly is not installed. Install with
        ``pip install 'buildml[dashboard]'``.

    Notes
    -----
    **All charts are built, not just the ones you are about to show.** That is
    the right trade for the studio, which navigates between boards without a
    round trip, and wasteful if you want one chart. There is no per-chart entry
    point today.

    **Figure objects are live and mutable**: adjust a title or an axis before
    display if you need to.

    See Also
    --------
    build_chart_catalog : The same charts as JSON.
    render_chart_png : Rasterising one.
    """
    go, make_subplots = _require_plotly()
    with theme_palette(theme):
        figures: dict[str, Any] = {
            "severity_map": _fig_severity(go, report),
            "missing_rates": _fig_missing(go, report),
            "mi_vs_target": _fig_mi(go, report),
            "vif_bars": _fig_vif(go, report),
            "pca_variance": _fig_pca(go, report),
            "target_balance": _fig_target(go, report),
            "drift_flags": _fig_drift(go, report),
            "outlier_rates": _fig_outliers(go, report),
            "outlier_bounds": _fig_outlier_bounds(go, report),
            "zscore_outlier_rates": _fig_zscore_outliers(go, report),
            "multivariate_anomaly": _fig_multivariate_anomaly(go, report),
            "skew_profile": _fig_skew(go, report),
            "cardinality_entropy": _fig_cardinality(go, report),
            "normality_flags": _fig_normality(go, report),
            "quartile_spread": _fig_quartile_spread(go, report),
            "correlation_heatmap": _fig_corr(go, report, method="pearson"),
            "spearman_heatmap": _fig_corr(go, report, method="spearman"),
            "cramers_v_bars": _fig_cramers(go, report),
            "role_summary": _fig_roles(go, report),
        }
    _ = make_subplots
    return figures


def build_chart_catalog(
    report: dict[str, Any],
    *,
    theme: ThemeName | str = "light",
) -> dict[str, dict[str, Any]]:
    """Build the charts and serialise them for the browser.

    Plotly renders in the browser from a JSON description, so the server's job
    is to produce that description rather than an image. The charts stay
    interactive: hover, zoom, legend toggling: and no rasterisation happens
    server-side.

    Parameters
    ----------
    report:
        The report as a dict.
    theme:
        ``'light'`` or ``'dark'``.

    Returns
    -------
    dict
        Chart id to Plotly JSON, ready to embed in a page or return from an
        endpoint.

    Raises
    ------
    MissingExtraError
        If Plotly is not installed.

    Notes
    -----
    **This is not small.** A heatmap over 50 columns carries 2,500 values, and
    the whole catalogue can run to several megabytes: which is what makes the
    offline export a large file.

    See Also
    --------
    build_chart_figures : The figure objects instead.
    """
    return {key: _as_json(fig) for key, fig in build_chart_figures(report, theme=theme).items()}


def render_chart_png(
    fig: Any,
    *,
    width: int = 900,
    height: int | None = None,
    scale: float = 2.0,
) -> bytes | None:
    """Turn a figure into PNG bytes, or return ``None`` and let the caller cope.

    PDF export needs raster images, which means Kaleido: a headless browser
    that renders Plotly figures server-side. It is a heavy optional dependency
    and it fails in ways that are hard to predict: missing system libraries,
    sandboxed environments, containers without the right shared objects.

    So this never raises. A missing or broken Kaleido yields ``None``, and the
    PDF builder emits a placeholder instead of a chart. A briefing with one
    missing figure is worth more than an exception.

    Parameters
    ----------
    fig:
        A Plotly figure.
    width:
        Output width in pixels before scaling.
    height:
        Output height. Defaults to the figure's own layout height, or 420.
    scale:
        Resolution multiplier. 2.0 gives a sharp image on high-density displays
        and in print, at four times the bytes.

    Returns
    -------
    bytes or None
        PNG data, or ``None`` if Kaleido is unavailable or rendering failed.

    Notes
    -----
    **A ``None`` return hides the reason.** Both "not installed" and "installed
    but crashed" look identical here. If figures are silently missing from a
    PDF, test Kaleido directly.

    **Rasterising is slow**: a browser process per figure. A full catalogue
    takes seconds to tens of seconds.

    See Also
    --------
    buildml.dashboard.exports.export_pdf : The consumer.
    """
    try:
        import kaleido  # noqa: F401
    except ImportError:
        return None
    try:
        layout_height = None
        if hasattr(fig, "layout"):
            layout_height = getattr(fig.layout, "height", None)
        out_height = height or int(layout_height or 420)
        buffer = io.BytesIO()
        fig.write_image(buffer, format="png", width=width, height=out_height, scale=scale)
        return buffer.getvalue()
    except Exception:
        return None


def _as_json(fig: Any) -> dict[str, Any]:
    return fig.to_plotly_json()


def _numeric_per_column(report: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    uni = report.get("univariate") or {}
    per_column = uni.get("per_column") or {}
    roles = (report.get("overview") or {}).get("roles") or {}
    rows: list[tuple[str, dict[str, Any]]] = []
    if isinstance(per_column, dict):
        for name, stats in per_column.items():
            if (
                roles.get(name, "feature") == "feature"
                and isinstance(stats, dict)
                and stats.get("kind", "numeric") == "numeric"
            ):
                rows.append((str(name), stats))
    return rows


def _categorical_per_column(report: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    uni = report.get("univariate") or {}
    per_column = uni.get("per_column") or {}
    rows: list[tuple[str, dict[str, Any]]] = []
    if isinstance(per_column, dict):
        for name, stats in per_column.items():
            if isinstance(stats, dict) and str(stats.get("kind")) == "categorical":
                rows.append((str(name), stats))
    return rows


def _outlier_per_column(report: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    outliers = report.get("outliers") or {}
    per_column = outliers.get("per_column") or outliers.get("univariate") or {}
    rows: list[tuple[str, dict[str, Any]]] = []
    if isinstance(per_column, dict):
        for name, stats in per_column.items():
            if isinstance(stats, dict):
                rows.append((str(name), stats))
    return rows


def _fig_severity(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    findings = report.get("findings") or []
    order = ["info", "low", "medium", "high", "critical"]
    counts = {key: 0 for key in order}
    for item in findings:
        severity = str(item.get("severity", "info")).lower()
        counts[severity] = counts.get(severity, 0) + 1
    colors = {
        "info": _color("info"),
        "low": _color("accent_soft"),
        "medium": _color("warn"),
        "high": "#C2410C",
        "critical": _color("critical"),
    }
    ys = [counts[key] for key in order]
    ymax = max(ys) if ys else 0
    fig = go.Figure(
        data=[
            go.Bar(
                x=order,
                y=ys,
                marker_color=[colors[key] for key in order],
                text=ys,
                textposition="outside",
                textfont={"size": 11, "color": _color("ink")},
                cliponaxis=False,
                constraintext="none",
                hovertemplate="Severity=%{x}<br>Findings=%{y}<extra></extra>",
            )
        ]
    )
    fig.update_yaxes(
        title_text="Findings",
        rangemode="tozero",
        range=[0, ymax * 1.22 + 0.5] if ymax else None,
    )
    fig.update_xaxes(title_text="Severity", tickangle=0)
    _layout(fig, title="Finding severity map", height=380)
    fig.update_layout(margin={"l": 64, "r": 36, "t": 72, "b": 64})
    _footnote(fig, "Severity ranks workflow impact, not visual emphasis.")
    return fig


def _fig_missing(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    quality = report.get("quality") or {}
    rates = quality.get("missing_rate_by_column") or {}
    items = sorted(
        ((str(k), float(v)) for k, v in rates.items() if float(v) > 0),
        key=lambda item: item[1],
        reverse=True,
    )[:20]
    if not items:
        return _empty_fig(go, "Missingness by column", "No missing values observed.")
    labels, values = zip(*items, strict=True)
    counts = quality.get("missing_by_column") or {}
    rate_labels = ["<0.1%" if v < 0.001 else f"{v:.1%}" for v in values]
    fig = go.Figure(
        go.Bar(
            x=list(values),
            y=list(labels),
            orientation="h",
            marker_color=_color("warn"),
            text=rate_labels,
            customdata=[
                f"{counts[name]:,} missing" if name in counts else label
                for name, label in zip(labels, rate_labels, strict=True)
            ],
            textposition="outside",
            textfont={"size": 10, "color": _color("ink")},
            cliponaxis=False,
            hovertemplate="%{y}<br>%{customdata}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Missing rate", tickformat=".0%")
    fig.update_yaxes(title_text="")
    _finish_hbar(
        fig,
        labels=labels,
        values=values,
        title="Top missing rates (full frame)",
        has_outside_text=True,
        xmax=max(0.05, max(values) * 1.22),
    )
    return fig


def _fig_mi(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    mi = (report.get("bivariate") or {}).get("mutual_information_vs_target") or {}
    scored = []
    for key, value in mi.items():
        try:
            scored.append((str(key), float(value)))
        except (TypeError, ValueError):
            if isinstance(value, dict) and value.get("score") is not None:
                scored.append((str(key), float(value["score"])))
    scored.sort(key=lambda item: item[1], reverse=True)
    scored = scored[:15]
    if not scored:
        return _empty_fig(go, "Mutual information vs target", "Target or features unavailable.")
    labels, values = zip(*scored, strict=True)
    fig = go.Figure(
        go.Bar(
            x=list(values),
            y=list(labels),
            orientation="h",
            marker_color=_color("accent"),
            text=[f"{v:.3g}" for v in values],
            textposition="outside",
            textfont={"size": 10, "color": _color("ink")},
            cliponaxis=False,
            hovertemplate="%{y}<br>MI=%{x:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Mutual information (association, not causation)")
    _finish_hbar(
        fig,
        labels=labels,
        values=values,
        title="Mutual information vs target",
        has_outside_text=True,
    )
    _footnote(fig, "High MI is a review cue for usefulness or leakage-like proxies.")
    return fig


def _fig_vif(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    rows = (report.get("multivariate") or {}).get("vif") or []
    cleaned = [
        (str(row.get("column")), float(row.get("vif")))
        for row in rows
        if isinstance(row, dict) and row.get("vif") is not None
    ]
    cleaned.sort(key=lambda item: item[1], reverse=True)
    cleaned = cleaned[:15]
    if not cleaned:
        return _empty_fig(go, "Variance inflation factors", "VIF was not available.")
    labels, values = zip(*cleaned, strict=True)
    colors = [_color("critical") if v >= 5 else _color("info") for v in values]
    fig = go.Figure(
        go.Bar(
            x=list(values),
            y=list(labels),
            orientation="h",
            marker_color=colors,
            text=[f"{v:.2f}" for v in values],
            textposition="outside",
            textfont={"size": 10, "color": _color("ink")},
            cliponaxis=False,
            hovertemplate="%{y}<br>VIF=%{x:.2f}<extra></extra>",
        )
    )
    fig.add_vline(
        x=5,
        line_dash="dot",
        line_color=_color("warn"),
        annotation_text="review flag (VIF=5)",
        annotation_position="top",
    )
    fig.update_xaxes(title_text="VIF")
    _finish_hbar(
        fig,
        labels=labels,
        values=values,
        title="Variance inflation factors",
        has_outside_text=True,
        xmax=max(5.0, max(values) * 1.22),
    )
    return fig


def _fig_pca(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    pca = (report.get("multivariate") or {}).get("pca") or {}
    ratios = pca.get("explained_variance_ratio") or []
    if not ratios:
        return _empty_fig(go, "PCA explained variance", "PCA summary unavailable.")
    xs = [f"PC{i + 1}" for i in range(len(ratios))]
    cumulative = []
    total = 0.0
    for value in ratios:
        total += float(value)
        cumulative.append(total)
    share = [float(v) for v in ratios]
    fig = go.Figure()
    fig.add_bar(
        x=xs,
        y=share,
        name="Component share",
        marker_color=_color("info"),
        text=[f"{v:.1%}" for v in share],
        textposition="outside",
        textfont={"size": 10, "color": _color("ink")},
        cliponaxis=False,
        hovertemplate="%{x}: %{y:.1%}<extra></extra>",
    )
    fig.add_scatter(
        x=xs,
        y=cumulative,
        name="Cumulative",
        mode="lines+markers",
        line={"color": _color("accent"), "width": 2.5},
        hovertemplate="Cumulative %{y:.1%}<extra></extra>",
    )
    ymax = max(max(share, default=0.0), max(cumulative, default=0.0), 0.05)
    fig.update_yaxes(
        title_text="Explained variance",
        tickformat=".0%",
        range=[0, min(1.15, ymax * 1.22 + 0.02)],
    )
    tickangle = -30 if len(xs) > 8 else 0
    fig.update_xaxes(tickangle=tickangle)
    _layout(fig, title="PCA explained variance", height=420)
    fig.update_layout(margin={"l": 64, "r": 36, "t": 72, "b": 80 if tickangle else 64})
    return fig


def _fig_target(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    target = report.get("target") or {}
    summary = target.get("summary") if isinstance(target.get("summary"), dict) else {}
    balance = target.get("class_balance") or target.get("balance") or {}
    if isinstance(balance, dict) and balance:
        labels = [str(k) for k in balance]
        values = [float(balance[k]) for k in balance]
    else:
        counts = (
            target.get("value_counts")
            or (summary.get("class_counts") if summary else None)
            or {}
        )
        if not counts:
            return _empty_fig(go, "Target balance", "No classification balance available.")
        labels = [str(k) for k in counts]
        values = [float(counts[k]) for k in counts]
    ymax = max(values) if values else 0.0
    texts = []
    total = sum(values) or 1.0
    for value in values:
        share = value / total
        # Short bar labels - full count/share stays in hover to avoid wrap collisions.
        if 0 < share < 0.001:
            texts.append("<0.1%")
        else:
            texts.append(f"{share:.0%}" if share >= 0.01 else f"{share:.1%}")
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=_color("series")[: len(labels)],
            text=texts,
            textposition="outside",
            textfont={"size": 11, "color": _color("ink")},
            cliponaxis=False,
            constraintext="none",
            hovertemplate="Class=%{x}<br>Count=%{y}<br>Share=%{text}<extra></extra>",
        )
    )
    fig.update_yaxes(
        title_text="Count or rate",
        rangemode="tozero",
        range=[0, ymax * 1.35 + 0.5] if ymax else None,
        automargin=True,
    )
    tickangle = -30 if len(labels) > 6 else 0
    fig.update_xaxes(title_text="Class", tickangle=tickangle, automargin=True)
    _layout(fig, title="Target class balance", height=400)
    fig.update_layout(
        margin={"l": 64, "r": 36, "t": 88, "b": 96 if tickangle else 72},
        uniformtext={"minsize": 10, "mode": "hide"},
    )
    return fig


def _fig_drift(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    drift = report.get("drift") or {}
    if not drift.get("available"):
        return _empty_fig(go, "Train/test drift", "Drift requires a Session split.")
    scores = drift.get("scores") or drift.get("column_scores") or {}
    items: list[tuple[str, float]] = []
    if isinstance(scores, dict) and scores:
        items = sorted(
            ((str(k), float(v)) for k, v in scores.items()),
            key=lambda item: item[1],
            reverse=True,
        )[:15]
    else:
        for row in drift.get("numeric_drift") or []:
            if isinstance(row, dict) and row.get("column") is not None:
                try:
                    items.append((str(row["column"]), float(row.get("ks_stat") or 0.0)))
                except (TypeError, ValueError):
                    continue
        for row in drift.get("categorical_drift") or []:
            if isinstance(row, dict) and row.get("column") is not None:
                try:
                    items.append((str(row["column"]), float(row.get("js_divergence") or 0.0)))
                except (TypeError, ValueError):
                    continue
        items.sort(key=lambda item: item[1], reverse=True)
        items = items[:15]
        if not items:
            flagged = flagged_column_names(drift.get("flagged_columns"))
            items = [(name, 1.0) for name in flagged[:15]]
    if not items:
        return _empty_fig(go, "Train/test drift", "No drift flags or scores reported.")
    labels, values = zip(*items, strict=True)
    fig = go.Figure(
        go.Bar(
            x=list(values),
            y=list(labels),
            orientation="h",
            marker_color=_color("critical"),
            text=[f"{v:.3g}" for v in values],
            textposition="outside",
            textfont={"size": 10, "color": _color("ink")},
            cliponaxis=False,
            hovertemplate="%{y}<br>score=%{x:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Drift score / flag intensity")
    _finish_hbar(
        fig,
        labels=labels,
        values=values,
        title="Train/test drift signals",
        has_outside_text=True,
    )
    return fig


def _fig_outliers(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    items: list[tuple[str, float, int]] = []
    for name, stats in _outlier_per_column(report):
        rate = stats.get("iqr_outlier_rate")
        if rate is None:
            rate = stats.get("rate")
        if rate is None:
            rate = stats.get("outlier_rate")
        if rate is None:
            continue
        count = int(stats.get("iqr_outlier_count") or stats.get("count") or 0)
        items.append((name, float(rate), count))
    items.sort(key=lambda item: item[1], reverse=True)
    items = items[:15]
    if not items:
        return _empty_fig(go, "IQR outlier rates", "No univariate IQR outlier rates found.")
    labels = [item[0] for item in items]
    values = [item[1] for item in items]
    counts = [item[2] for item in items]
    colors = [
        _color("critical") if rate >= 0.05 else _color("warn") if rate > 0 else _color("accent")
        for rate in values
    ]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            customdata=counts,
            text=[f"{rate:.1%}" for rate in values],
            textposition="outside",
            textfont={"size": 10, "color": _color("ink")},
            cliponaxis=False,
            hovertemplate="%{y}<br>IQR outlier rate=%{x:.1%}<br>count=%{customdata}<extra></extra>",
        )
    )
    fig.add_vline(
        x=0.05,
        line_dash="dot",
        line_color=_color("critical"),
        annotation_text="5% review flag",
        annotation_position="top",
    )
    fig.update_xaxes(title_text="IQR outlier rate (1.5×IQR rule)", tickformat=".0%")
    _finish_hbar(
        fig,
        labels=labels,
        values=values,
        title="Univariate IQR outlier screens",
        has_outside_text=True,
        xmax=max(0.05, max(values) * 1.25 if values else 0.05),
    )
    _footnote(fig, "Flags are review candidates, not automatic deletion criteria.")
    return fig


def _fig_outlier_bounds(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    items: list[tuple[str, float, float, float]] = []
    for name, stats in _outlier_per_column(report):
        bounds = stats.get("iqr_bounds")
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            continue
        try:
            lower, upper = float(bounds[0]), float(bounds[1])
        except (TypeError, ValueError):
            continue
        if upper < lower:
            continue
        mid = (lower + upper) / 2.0
        items.append((name, lower, upper, mid))
    items.sort(key=lambda item: abs(item[2] - item[1]), reverse=True)
    items = items[:12]
    if not items:
        return _empty_fig(go, "IQR fences by column", "IQR bounds unavailable.")
    labels = [item[0] for item in items]
    lowers = [item[1] for item in items]
    uppers = [item[2] for item in items]
    mids = [item[3] for item in items]
    fig = go.Figure()
    fig.add_scatter(
        x=mids,
        y=labels,
        mode="markers",
        marker={"size": 9, "color": _color("accent")},
        error_x={
            "type": "data",
            "symmetric": False,
            "array": [u - m for u, m in zip(uppers, mids, strict=True)],
            "arrayminus": [m - lo for m, lo in zip(mids, lowers, strict=True)],
            "color": _color("info"),
            "thickness": 2.2,
            "width": 6,
        },
        customdata=list(zip(lowers, uppers, strict=True)),
        hovertemplate=(
            "%{y}<br>lower=%{customdata[0]:.4g}<br>upper=%{customdata[1]:.4g}<extra></extra>"
        ),
        name="IQR fence",
    )
    fig.update_yaxes(title_text="")
    fig.update_xaxes(title_text="Value scale (IQR fence midpoint ± bounds)")
    _finish_hbar(
        fig,
        labels=labels,
        title="IQR fences by feature",
        height_per=32,
        has_outside_text=False,
    )
    _footnote(fig, "Fence width reflects robust scale; compare with domain units.")
    return fig


def _fig_zscore_outliers(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    items: list[tuple[str, float, int]] = []
    for name, stats in _outlier_per_column(report):
        rate = stats.get("zscore_abs_gt_3_rate")
        if rate is None:
            continue
        count = int(stats.get("zscore_abs_gt_3") or 0)
        items.append((name, float(rate), count))
    items.sort(key=lambda item: item[1], reverse=True)
    items = items[:15]
    if not items:
        return _empty_fig(go, "|z| > 3 rates", "No z-score outlier rates found.")
    labels = [item[0] for item in items]
    values = [item[1] for item in items]
    counts = [item[2] for item in items]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=_color("info"),
            customdata=counts,
            text=[f"{rate:.1%}" for rate in values],
            textposition="outside",
            textfont={"size": 10, "color": _color("ink")},
            cliponaxis=False,
            hovertemplate="%{y}<br>|z|>3 rate=%{x:.1%}<br>count=%{customdata}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Share of rows with |z-score| > 3", tickformat=".0%")
    _finish_hbar(
        fig,
        labels=labels,
        values=values,
        title="Gaussian |z| > 3 screens",
        has_outside_text=True,
        xmax=max(0.05, max(values) * 1.25 if values else 0.05),
    )
    _footnote(fig, "Gaussian z-scores are brittle for skewed or heavy-tailed columns.")
    return fig


def _fig_multivariate_anomaly(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    multi = (report.get("outliers") or {}).get("multivariate") or {}
    if not isinstance(multi, dict) or not multi:
        return _empty_fig(
            go,
            "Multivariate anomaly screen",
            "IsolationForest screen needs ≥2 numeric columns and ≥30 complete rows.",
        )
    rate = float(multi.get("anomaly_rate") or 0.0)
    count = int(multi.get("anomaly_count") or 0)
    n_rows = int(multi.get("n_rows_scored") or 0)
    method = str(multi.get("method") or "isolation_forest")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=rate * 100.0,
            number={
                "suffix": "%",
                "font": {"size": 36, "color": _color("ink")},
            },
            title={
                "text": f"{method.replace('_', ' ').title()} anomaly rate",
                "font": {"size": 14, "color": _color("ink")},
            },
            delta={"font": {"color": _color("muted")}},
            gauge={
                "axis": {
                    "range": [0, max(15.0, rate * 100.0 * 1.4)],
                    "tickfont": {"color": _color("ink")},
                    "tickcolor": _color("grid"),
                },
                "bar": {"color": _color("accent")},
                "bordercolor": _color("grid"),
                "steps": [
                    *_color("gauge_steps"),
                    {
                        "range": [10, max(15.0, rate * 100.0 * 1.4)],
                        "color": _color("gauge_hot"),
                    },
                ],
                "threshold": {
                    "line": {"color": _color("critical"), "width": 2},
                    "thickness": 0.75,
                    "value": 5,
                },
            },
        )
    )
    _layout(fig, title="Multivariate anomaly summary", height=360)
    _footnote(
        fig,
        f"{count:,} anomalies in {n_rows:,} scored rows · 5% gauge mark is a review cue.",
        y=-0.08,
    )
    return fig


def _fig_skew(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    items: list[tuple[str, float]] = []
    for name, stats in _numeric_per_column(report):
        skew = stats.get("skew")
        if skew is None:
            continue
        items.append((name, float(skew)))
    items.sort(key=lambda item: abs(item[1]), reverse=True)
    items = items[:15]
    if not items:
        return _empty_fig(go, "Skewness profile", "No numeric skew values available.")
    labels = [item[0] for item in items]
    values = [item[1] for item in items]
    colors = [
        _color("critical")
        if abs(v) >= 1.5
        else _color("warn")
        if abs(v) >= 0.75
        else _color("accent")
        for v in values
    ]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.2f}" for v in values],
            textposition="outside",
            textfont={"size": 10, "color": _color("ink")},
            cliponaxis=False,
            hovertemplate="%{y}<br>skew=%{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color=_color("muted"), line_width=1)
    fig.add_vline(x=0.75, line_dash="dot", line_color=_color("warn"))
    fig.add_vline(x=-0.75, line_dash="dot", line_color=_color("warn"))
    fig.update_xaxes(title_text="Sample skewness (analysis frame)")
    span = max(0.05, max(abs(v) for v in values))
    _finish_hbar(
        fig,
        labels=labels,
        values=[abs(v) for v in values],
        title="Numeric skewness profile",
        has_outside_text=True,
        xmin=-span * 1.25,
        xmax=span * 1.25,
        pad_ratio=0.0,
    )
    _footnote(
        fig,
        (
            "Dashed lines at ±0.75 flag values to review."
            if span * 1.25 >= 0.75
            else "All shown skew values fall between −0.75 and 0.75."
        ),
    )
    return fig


def _fig_cardinality(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    items: list[tuple[str, int, float]] = []
    for name, stats in _categorical_per_column(report):
        nunique = stats.get("nunique")
        if nunique is None:
            continue
        entropy = float(stats.get("entropy_bits") or 0.0)
        items.append((name, int(nunique), entropy))
    items.sort(key=lambda item: item[1], reverse=True)
    items = items[:15]
    if not items:
        # Fall back to categorical_uniques map when per_column empty.
        uniques = (report.get("univariate") or {}).get("categorical_uniques") or {}
        items = [(str(k), int(v), 0.0) for k, v in uniques.items()]
        items.sort(key=lambda item: item[1], reverse=True)
        items = items[:15]
    if not items:
        return _empty_fig(go, "Categorical cardinality", "No categorical columns profiled.")
    labels = [item[0] for item in items]
    nuniques = [item[1] for item in items]
    entropies = [item[2] for item in items]
    fig = go.Figure()
    fig.add_bar(
        x=nuniques,
        y=labels,
        orientation="h",
        name="nunique",
        marker_color=_color("info"),
        customdata=entropies,
        text=[str(n) for n in nuniques],
        textposition="outside",
        textfont={"size": 10, "color": _color("ink")},
        cliponaxis=False,
        hovertemplate="%{y}<br>nunique=%{x}<br>entropy=%{customdata:.3f} bits<extra></extra>",
    )
    fig.update_xaxes(title_text="Distinct levels (analysis frame)")
    _finish_hbar(
        fig,
        labels=labels,
        values=[float(n) for n in nuniques],
        title="Categorical cardinality & entropy",
        has_outside_text=True,
    )
    _footnote(fig, "High cardinality widens one-hot encodings; inspect rare-level rates.")
    return fig


def _fig_normality(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    items: list[tuple[str, float, str, bool | None]] = []
    for name, stats in _numeric_per_column(report):
        pvalue = stats.get("normality_pvalue")
        if pvalue is None:
            continue
        method = str(stats.get("normality_method") or "normality screen")
        flag = stats.get("appears_non_normal")
        items.append((name, float(pvalue), method, flag if isinstance(flag, bool) else None))
    items.sort(key=lambda item: item[1])
    items = items[:15]
    if not items:
        return _empty_fig(go, "Normality screens", "No normality p-values available.")
    labels = [item[0] for item in items]
    pvalues = [item[1] for item in items]
    methods = [item[2] for item in items]
    colors = [
        _color("critical") if (flag is True or p < 0.05) else _color("accent")
        for p, flag in ((item[1], item[3]) for item in items)
    ]
    fig = go.Figure(
        go.Bar(
            x=pvalues,
            y=labels,
            orientation="h",
            marker_color=colors,
            customdata=methods,
            text=[f"{p:.2g}" for p in pvalues],
            textposition="outside",
            textfont={"size": 10, "color": _color("ink")},
            cliponaxis=False,
            hovertemplate="%{y}<br>p=%{x:.4g}<br>%{customdata}<extra></extra>",
        )
    )
    fig.add_vline(
        x=0.05,
        line_dash="dot",
        line_color=_color("warn"),
        annotation_text="α=0.05",
        annotation_position="top",
    )
    fig.update_xaxes(title_text="Normality screen p-value", type="log")
    # Log axes: skip forced linear xmax; still reserve label/value lanes.
    _finish_hbar(
        fig,
        labels=labels,
        title="Normality screens (log p-scale)",
        has_outside_text=True,
    )
    _footnote(fig, "p-values are unadjusted screens; large n makes tiny effects 'significant'.")
    return fig


def _fig_quartile_spread(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    items: list[tuple[str, dict[str, float]]] = []
    for name, stats in _numeric_per_column(report):
        needed = ("q05", "q25", "median", "q75", "q95")
        if any(stats.get(key) is None for key in needed):
            continue
        items.append(
            (
                name,
                {key: float(stats[key]) for key in needed},
            )
        )
    items = items[:12]
    if not items:
        return _empty_fig(go, "Quartile spread", "Numeric quartile summaries unavailable.")
    labels = [item[0] for item in items]
    # Synthetic box traces from analyzer quantiles (no raw samples required).
    fig = go.Figure()
    for index, (name, qs) in enumerate(items):
        low = qs["q05"]
        span = qs["q95"] - low
        scaled = {key: (value - low) / span if span else 0.5 for key, value in qs.items()}
        fig.add_box(
            name=name,
            y=[name],
            width=0.5,
            orientation="h",
            q1=[scaled["q25"]],
            median=[scaled["median"]],
            q3=[scaled["q75"]],
            lowerfence=[scaled["q05"]],
            upperfence=[scaled["q95"]],
            marker_color=_color("series")[index % len(_color("series"))],
            hovertemplate=(
                "%{y}<br>"
                + "<br>".join(f"{key} = {qs[key]:.5g}" for key in needed)
                + "<extra></extra>"
            ),
        )
    fig.update_layout(showlegend=False, boxmode="overlay")
    fig.update_yaxes(categoryorder="array", categoryarray=labels)
    fig.update_xaxes(title_text="Position within each column’s percentile span")
    _finish_hbar(
        fig,
        labels=labels,
        title="Numeric quartile shape",
        height_per=36,
        base_height=160,
    )
    _footnote(fig, "Each column uses its own 5th–95th percentile span. Hover for the original values.")
    return fig


def _fig_corr(
    go: Any,
    report: dict[str, Any],
    *,
    method: Literal["pearson", "spearman"] = "pearson",
) -> dict[str, Any]:
    bivariate = report.get("bivariate") or {}
    if method == "spearman":
        matrix = bivariate.get("spearman") or bivariate.get("correlation_spearman")
        title = "Spearman correlation (numeric ranks)"
        empty = "Spearman matrix unavailable."
        coeff = "ρ"
    else:
        matrix = (
            bivariate.get("pearson")
            or bivariate.get("correlation_pearson")
            or bivariate.get("correlation")
        )
        title = "Pearson correlation (numeric)"
        empty = "Pearson matrix unavailable."
        coeff = "r"
    if not isinstance(matrix, dict) or not matrix:
        return _empty_fig(go, title, empty)
    # A column can itself be named "columns" or "matrix" in a nested report.
    legacy_columns = matrix.get("columns")
    legacy_values = matrix.get("matrix")
    if isinstance(legacy_columns, (list, tuple)) and isinstance(legacy_values, (list, tuple)):
        columns = [str(c) for c in legacy_columns]
        z = legacy_values
    else:
        columns = [str(c) for c in matrix]
        z = []
        for row_key in columns:
            row = matrix.get(row_key) or {}
            z.append([_safe_float(row.get(col)) for col in columns])
    if len(columns) > 18:
        columns = columns[:18]
        z = [row[:18] for row in z[:18]]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=columns,
            y=columns,
            colorscale=_color("heatmap"),
            zmin=-1,
            zmax=1,
            colorbar={
                "title": {"text": coeff, "font": {"color": _color("ink")}},
                "tickfont": {"color": _color("ink")},
                "outlinecolor": _color("grid"),
            },
            hovertemplate=f"%{{y}} vs %{{x}}<br>{coeff}=%{{z:.3f}}<extra></extra>",
        )
    )
    n = len(columns)
    short_ticks = _short_ticks(columns)
    _layout(fig, title=title, height=max(480, 28 * n + 180))
    fig.update_layout(
        margin={
            "l": _label_margin(short_ticks, base=86),
            "r": 48,
            "t": 64,
            "b": 112,
        }
    )
    fig.update_xaxes(
        tickangle=-55,
        tickvals=columns,
        ticktext=short_ticks,
        tickfont={"color": _color("ink"), "size": 10},
        automargin=True,
    )
    fig.update_yaxes(
        tickvals=columns,
        ticktext=short_ticks,
        tickfont={"color": _color("ink"), "size": 10},
        automargin=True,
    )
    _footnote(
        fig,
        (
            "Rank association; less sensitive to linear-scale outliers than Pearson."
            if method == "spearman"
            else "Linear association on raw numeric scale; pairwise complete observations."
        ),
        y=-0.18,
    )
    return fig


def _fig_cramers(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    pairs = (report.get("bivariate") or {}).get("categorical_pairs") or []
    scored: list[tuple[str, float]] = []
    for item in pairs:
        if not isinstance(item, dict):
            continue
        value = item.get("cramers_v")
        if value is None:
            continue
        label = f"{item.get('a')} × {item.get('b')}"
        scored.append((label, float(value)))
    scored.sort(key=lambda item: item[1], reverse=True)
    scored = scored[:15]
    if not scored:
        return _empty_fig(
            go,
            "Cramér's V (categorical pairs)",
            "No categorical-pair Cramér's V values available.",
        )
    labels = [item[0] for item in scored]
    values = [item[1] for item in scored]
    colors = [
        _color("critical") if v >= 0.5 else _color("warn") if v >= 0.25 else _color("accent")
        for v in values
    ]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.2f}" for v in values],
            textposition="outside",
            textfont={"size": 10, "color": _color("ink")},
            cliponaxis=False,
            hovertemplate="%{y}<br>Cramér's V=%{x:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.25, line_dash="dot", line_color=_color("warn"))
    fig.add_vline(x=0.5, line_dash="dot", line_color=_color("critical"))
    fig.update_xaxes(title_text="Cramér's V (0–1)")
    _finish_hbar(
        fig,
        labels=labels,
        values=values,
        title="Cramér's V for categorical pairs",
        has_outside_text=True,
        xmax=1.15,
    )
    _footnote(fig, "0.25 / 0.5 dashed lines are conventional association review cues, not proof.")
    return fig


def _fig_roles(go: Any, report: dict[str, Any]) -> dict[str, Any]:
    overview = report.get("overview") or {}
    role_counts = overview.get("role_counts")
    roles = overview.get("roles") or {}
    labels: list[str]
    values: list[float]
    if isinstance(role_counts, dict) and role_counts:
        labels = [str(key) for key in role_counts]
        values = [float(role_counts[key]) for key in role_counts]
    elif isinstance(roles, dict) and roles:
        # Column -> role name map from Session metadata / overview.
        tallies: dict[str, float] = {}
        sample_value = next(iter(roles.values()), None)
        if isinstance(sample_value, (int, float)) and not isinstance(sample_value, bool):
            labels = [str(key) for key in roles]
            values = [float(roles[key]) for key in roles]
        else:
            for role_name in roles.values():
                key = str(role_name)
                tallies[key] = tallies.get(key, 0.0) + 1.0
            undeclared = max(int(overview.get("n_columns") or len(roles)) - len(roles), 0)
            if undeclared:
                tallies["undeclared role"] = float(undeclared)
            labels = list(tallies)
            values = [tallies[key] for key in labels]
    else:
        eligible = len(overview.get("eligible_feature_columns") or [])
        excluded = len(overview.get("excluded_from_feature_analysis") or [])
        labels = ["eligible features", "excluded from feature analysis"]
        values = [float(eligible), float(excluded)]
    if not any(values):
        return _empty_fig(go, "Role / eligibility summary", "No role summary available.")
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.55,
            marker={"colors": _color("series")},
            hovertemplate="%{label}<br>n=%{value}<br>%{percent}<extra></extra>",
            textinfo="percent",
            textposition="outside",
            textfont={"size": 11, "color": _color("ink")},
            insidetextorientation="horizontal",
            sort=False,
        )
    )
    _layout(fig, title="Role / eligibility summary", height=420)
    fig.update_layout(
        margin={"l": 48, "r": 48, "t": 72, "b": 72},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.08,
            "x": 0,
            "font": {"size": 11, "color": _color("ink")},
        },
        uniformtext={"minsize": 10, "mode": "hide"},
    )
    return fig


def _empty_fig(go: Any, title: str, message: str) -> dict[str, Any]:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 14, "color": _color("muted")},
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    _layout(fig, title=title, height=300)
    return fig


def _safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None
