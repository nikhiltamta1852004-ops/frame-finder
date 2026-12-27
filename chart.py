"""Render a standalone breakdown of five retrieved slots per query."""

import csv
from pathlib import Path


def render(rows):
    colors = ["#00796b", "#d9e2ed", "#c24136"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 312">',
        '<rect width="960" height="312" rx="18" fill="#f5f8fb"/>',
        '<g font-family="Arial,sans-serif" fill="#152a40" font-size="17">',
    ]

    def text(x, y, label, extra=""):
        parts.append(f'<text x="{x}" y="{y}" {extra}>{label}</text>')

    methods = ["Full sentence", "Include only", "Exclusion score", "Paired prompts"]
    names = ["Full sentence", "Subject only", "Direct subtraction", "Paired prompts"]
    total = len(rows) * 5 // len(methods)
    text(
        30,
        40,
        f"What appeared in the top five?   /   {total} result slots per method",
        'font-weight="bold" font-size="23"',
    )
    for x, color, label in zip(
        [30, 250, 575],
        colors,
        ["Correct match", "Neither object labelled", "Excluded object present"],
    ):
        parts.append(f'<circle cx="{x + 7}" cy="77" r="7" fill="{color}"/>')
        text(x + 22, 83, label)
    for i, method in enumerate(methods):
        group = [r for r in rows if r["method"] == method]
        good, bad = [
            round(5 * sum(float(r[k]) for r in group))
            for k in ("precision", "violations")
        ]
        y, x = 106 + 49 * i, 213
        text(30, y + 23, names[i])
        for n, color in zip([good, total - good - bad, bad], colors):
            width = 716 * n / total
            parts.append(
                f'<rect x="{x}" y="{y}" width="{width}" height="35" fill="{color}"/>'
            )
            ink = "#152a40" if color == colors[1] else "white"
            text(
                x + width / 2,
                y + 23,
                n,
                f'text-anchor="middle" fill="{ink}" font-weight="bold"',
            )
            x += width
    return "\n".join(parts + ["</g></svg>"])


if __name__ == "__main__":
    with open("objects.csv") as f:
        Path("comparison.svg").write_text(
            render(list(csv.DictReader(f))), encoding="utf-8"
        )
