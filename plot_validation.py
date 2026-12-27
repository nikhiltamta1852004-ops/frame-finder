"""Make a dependency-free comparison from validation/summary.csv."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "validation"


def draw(rows):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 410">',
        '<rect width="1020" height="410" rx="18" fill="#f4f7fa"/>',
        '<g font-family="Arial, sans-serif" fill="#163244">',
    ]

    def label(x, y, message, size=15, align="start", weight=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{message}</text>'
        )

    label(32, 43, "How exclusion weight changes the top five", 25, weight=700)
    label(
        32,
        72,
        "COCO val2017   /   5,000 images   /   121 queries   /   Each panel uses its own scale",
    )
    colors = {
        "Exclusion score": "#007564",
        "Paired prompts": "#7049b1",
        "Full sentence": "#a55127",
    }
    for x, (method, color) in zip([36, 254, 465], colors.items()):
        svg.append(f'<rect x="{x}" y="97" width="23" height="4" fill="{color}"/>')
        label(
            x + 32, 104, "Direct subtraction" if method == "Exclusion score" else method
        )
    for i, (key, title) in enumerate(
        [
            ("precision", "Precision@5 ↑"),
            ("recall", "Recall@5 ↑"),
            ("violations", "Violation rate@5 ↓"),
        ]
    ):
        left = 72 + i * 329
        maximum = max(float(row[key]) for row in rows)
        step = 0.01 if maximum < 0.1 else 0.05
        high = (int(maximum / step) + 1) * step
        label(left, 150, title, 18, weight=700)
        for frac in [0, 0.5, 1]:
            y = 337 - 160 * frac
            label(left - 9, y + 5, f"{high * frac * 100:g}%", 13, "end")
            svg.append(f'<path d="M{left} {y}h244" stroke="#cedbe3"/>')
        for j, w in enumerate(["0", "0.25", "0.5", "0.75", "1"]):
            label(left + j * 61, 361, w, 14, "middle")
        label(left + 122, 389, "Exclusion weight", 14, "middle")
        for method, color in colors.items():
            group = [r for r in rows if r["method"] == method]
            if method == "Full sentence":
                y = 337 - 160 * float(group[0][key]) / high
                svg.append(
                    f'<path d="M{left} {y}h244" stroke="{color}" stroke-width="2.5" stroke-dasharray="6 4"/>'
                )
                continue
            points = [
                (left + 244 * float(r["weight"]), 337 - 160 * float(r[key]) / high)
                for r in group
            ]
            coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            svg.append(
                f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3"/>'
            )
            for x, y in points:
                svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}"/>')
    return "\n".join(svg + ["</g></svg>"])


if __name__ == "__main__":
    with (ROOT / "summary.csv").open() as f:
        (ROOT / "weights.svg").write_text(
            draw(list(csv.DictReader(f))), encoding="utf-8"
        )
