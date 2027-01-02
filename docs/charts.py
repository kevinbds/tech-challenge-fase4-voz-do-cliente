"""Gráficos em SVG para os slides e o relatório, desenhados a partir de reports/."""

from html import escape

BLUE, GRAY, LINE, INK, MUTED = "#1c5cab", "#aab6c3", "#c9d3df", "#191919", "#5c6670"


def _svg(width: int, height: int, parts: list[str], title: str) -> str:
    return (
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape(title)}">{"".join(parts)}</svg>'
    )


def _text(x: float, y: float, text: str, size: int = 22, **style: str) -> str:
    extra = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in style.items())
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}"{extra}>{escape(text)}</text>'


def _bar(x: float, y: float, width: float, height: float, color: str) -> str:
    """Barra com a ponta arredondada e a base reta."""
    r = min(4, width)
    return (
        f'<path fill="{color}" d="M{x:.1f} {y:.1f}h{width - r:.1f}q{r} 0 {r} {r}v{height - 2 * r}'
        f'q0 {r} -{r} {r}h-{width - r:.1f}z"/>'
    )


def bars(
    rows: list[dict], title: str, width: int = 1100, label_width: int = 380, step: int = 58
) -> str:
    """Barras deitadas. Linha: label, value, text; opcionais: strong (cor), low e high."""
    top = max(row.get("high", row["value"]) for row in rows)
    scale = (width - label_width - 130) / top
    parts = []
    for i, row in enumerate(rows):
        y = i * step + 10
        middle = y + 15
        end = row["value"] * scale
        strong = row.get("strong", True)
        parts.append(_text(label_width - 16, middle + 7, row["label"], fill=INK, text_anchor="end"))
        parts.append(_bar(label_width, y, end, 30, BLUE if strong else GRAY))
        if "low" in row:
            low, high = (label_width + row[k] * scale for k in ("low", "high"))
            parts.append(
                f'<path d="M{low:.1f} {middle}H{high:.1f}M{low:.1f} {middle - 6}v12'
                f'M{high:.1f} {middle - 6}v12" stroke="{INK}" stroke-width="2" fill="none"/>'
            )
            end = max(end, row["high"] * scale)
        parts.append(
            _text(label_width + end + 12, middle + 7, row["text"], fill=INK, font_weight="600")
        )
    return _svg(width, len(rows) * step, parts, title)
