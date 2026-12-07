"""
The PDF report of a trained model, built with ReportLab: the headline, the result charts from
figures.py, the models compared, and how the score was obtained.
"""

from __future__ import annotations

import io
from xml.sax.saxutils import escape

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from . import figures

FAMILY_COLUMNS = {"number": [("r2", "R²"), ("mae", "Typical error")], "class": [("accuracy", "Accuracy"), ("f1", "F1")]}


def _image(painter, width=7.0, height=4.4):
    """A figure as a PNG in memory. Pyplot is avoided: this may run off the main thread."""
    from reportlab.lib.units import inch
    from reportlab.platypus import Image
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    painter(fig)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180)
    buffer.seek(0)
    # 6.6 in is about the width of A4 inside the 0.8 in margins set in build_pdf.
    scale = min(6.6 / width, 1.0)
    return Image(buffer, width=width * scale * inch, height=height * scale * inch)


def build_pdf(r, project, path) -> None:
    """Write the report for run `r` of `project` to `path`."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    from .gui import describe_step, headline        # here, not at the top: gui imports this module

    styles = getSampleStyleSheet()
    body, small = styles["BodyText"], styles["BodyText"].clone("small", fontSize=7.5, leading=9.5)
    first, rest = headline(r).split("\n")
    story = [Paragraph(escape(f"{project.meta['title']}, {r['created'].replace('T', ' ')}"), small),
             Paragraph(escape(first), styles["Title"]), Paragraph(escape(rest), body), Spacer(1, 0.15 * inch)]
    if r["task"] == "number":
        story += [_image(lambda f: figures.fit(f.add_subplot(), r), 6, 5),
                  Paragraph(escape(f"The shaded range was set to hold 90% of unseen rows and held {r['coverage']:.0%}."), body)]
    else:
        story.append(_image(lambda f: figures.confusion(f.add_subplot(), r), 5, 4.2))
    story.append(_image(lambda f: figures.importance(f.add_subplot(), r), 7, 3.6))
    # With two classes, explain the second, as the window does by default.
    output = min(1, len(r["classes"]) - 1) if r["task"] == "class" and len(r["classes"]) == 2 else 0
    story.append(_image(lambda f: figures.swarm(f.add_subplot(), r, output), 7, 4.2))

    cols = FAMILY_COLUMNS[r["task"]]
    show = lambda k, v: f"{v:.3g}" if k == "mae" else f"{v:.3f}"          # noqa: E731
    rows = [["Model", "Share", *[t for _, t in cols], "Cross-validation"]]
    rows.append(["Combined", "", *[show(k, r["test"][k]) for k, _ in cols], show(cols[0][0], r["cv"][cols[0][0]])])
    for b in r["board"]:
        rows.append([b["name"], f"{b['weight']:.0%}" if b["weight"] else "not used",
                     *[show(k, b["test"][k]) for k, _ in cols], show(cols[0][0], b["cv"][cols[0][0]])])
    rows.append(["Always the average" if r["task"] == "number" else "Always the commonest", "",
                 *[show(k, r["baseline"][k]) for k, _ in cols], ""])
    table = Table(rows, hAlign="LEFT")
    table.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                               ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(figures.GRID)),
                               ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#d8ebe3")),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(figures.MUTED))]))
    story += [Spacer(1, 0.2 * inch), Paragraph("Models compared", styles["Heading2"]), table]

    how = {"random": "at random, with identical rows kept together",
           "group": "keeping rows that match in " + ", ".join(r["split_columns"]) + " together",
           "time": "by date, testing on the latest rows"}[r["split"]]
    story += [Paragraph("How this was done", styles["Heading2"]),
              Paragraph(escape(f"{r['rows']:,} rows were used. {r['held_out']:,} were set aside {how}. The models "
                               f"were trained on the rest with {r['folds']} folds, and the scores come only from the "
                               f"rows set aside. Training took {r['seconds']:.1f} s."), body)]
    story += [Paragraph(escape(n), body) for n in r["notes"]]
    withheld = {**r["leaks"], **r["unusable"]}
    if withheld:
        story += [Paragraph("Columns withheld", styles["Heading3"])]
        story += [Paragraph(escape(f"{n}: {why}"), body) for n, why in withheld.items()]
    if r["steps"]:
        story += [Paragraph("Changes made to the data", styles["Heading3"])]
        story += [Paragraph(escape(f"{i + 1}. {describe_step(t)}"), body) for i, t in enumerate(r["steps"])]
    if project.meta.get("note"):
        story.append(Paragraph(escape(f"Data source: {project.meta['note']}"), body))
    story.append(Paragraph(escape(f"Data file SHA-256 {r['data_sha256']}. Seed {r['seed']}. "
                                  + ", ".join(f"{k} {v}" for k, v in r["environment"].items())), small))
    SimpleDocTemplate(str(path), pagesize=A4, title=first, leftMargin=0.8 * inch, rightMargin=0.8 * inch).build(story)
