"""Builds the downloadable PDF from a saved assessment payload."""
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.app_utils import FEATURE_SPECS
from src.risk_engine import NOTES, TONES, UNSURE, label_of, next_steps, recommendations, show_answer, verdict_of

NAVY = colors.HexColor("#173B67")
BLUE = colors.HexColor("#2878B8")
LIGHT = colors.HexColor("#EAF1F8")

LIMITS = (
    "This estimate comes from a machine learning model trained on the CDC BRFSS 2015 survey, "
    "which is self-reported information from one country and one year. The label means a "
    "respondent reported prediabetes or diabetes. The estimate is a screening and awareness "
    "tool. It is not a diagnosis, it does not predict a confirmed future diagnosis, and the "
    "factors shown describe what the model used and not what causes diabetes."
)


def _pct(p):
    return f"{p * 100:.1f}%"


def build_pdf(payload, app_name="Diabetes Risk Estimator"):
    base = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica", fontSize=10, leading=14)
    small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=11, textColor=colors.HexColor("#475569"))
    h1 = ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=18, textColor=NAVY, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, textColor=NAVY, spaceBefore=10, spaceAfter=4)
    big = ParagraphStyle("big", parent=body, fontName="Helvetica-Bold", fontSize=22, leading=26, textColor=BLUE)

    def P(text, style=body):
        return Paragraph(escape(str(text)), style)

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title=f"{app_name} screening report")
    s = []
    s.append(P(f"{app_name} screening report", h1))
    s.append(P(f"Assessment date: {payload['ts']}", small))
    s.append(Spacer(1, 6))
    s.append(P("Research prototype. Not a medical diagnosis. Please discuss any health concern "
               "with a qualified healthcare professional.", small))

    # estimate
    s.append(P("Estimated screening probability", h2))
    if abs(payload["high"] - payload["low"]) < 1e-9:
        s.append(P(_pct(payload["point"]), big))
    else:
        s.append(P(f"{_pct(payload['low'])} to {_pct(payload['high'])}", big))
        s.append(P("Shown as a range because one or more answers were Not sure.", small))
    v = verdict_of(payload["category"])
    accent, text_c, bg = TONES[v["tone"]]
    vh = ParagraphStyle("vh", parent=body, fontName="Helvetica-Bold", fontSize=12, textColor=colors.HexColor(text_c))
    box = Table([[Paragraph(escape(v["headline"]), vh)], [Paragraph(escape(v["message"]), body)]], colWidths=[17 * cm])
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
        ("LINEBEFORE", (0, 0), (0, -1), 4, colors.HexColor(accent)),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    s.append(Spacer(1, 4))
    s.append(box)
    s.append(Spacer(1, 4))
    s.append(P(f"Category: {payload['category']}"))
    s.append(P(f"Screening threshold used in this project: {_pct(payload['threshold'])}. "
               f"Average in the training data: {_pct(payload['prevalence'])}."))
    s.append(P(f"The estimate is higher than {payload['percentile']:.0f}% of the "
               f"{payload['n_test']:,} respondents in the model's held-out test data."))
    band = payload.get("band")
    if band and band.get("observed") is not None:
        s.append(P(f"Among test respondents in the same band, {band['observed'] * 100:.0f}% "
                   f"reported diabetes or prediabetes."))
    for f in payload.get("flags", []):
        s.append(P("Note: " + f, small))

    # factors
    s.append(P("Main factors behind the estimate", h2))
    rows = [[P("Factor", small), P("Your answer", small), P("Effect on estimate", small)]]
    for f in payload["factors"]:
        rows.append([P(f["label"]), P(f["answer"]), P("Higher" if f["direction"] == "higher" else "Lower")])
    t = Table(rows, colWidths=[8 * cm, 5 * cm, 4 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c5d3e0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    s.append(t)
    for f in payload["factors"]:
        note = NOTES.get(f["feature"])
        if note:
            s.append(P(f"{f['label']}: {note}", small))

    # answers
    s.append(P("Information provided", h2))
    rows = [[P("Question", small), P("Answer", small)]]
    for name, val in payload["answers"].items():
        rows.append([P(label_of(name)), P(show_answer(name, val))])
    t = Table(rows, colWidths=[10 * cm, 7 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d5e0ea")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    s.append(t)

    # recommendations and next steps
    s.append(P("General health information", h2))
    s.append(P("This is general educational information. It does not mean that changing any "
               "factor will lower your risk.", small))
    for topic, text in recommendations(payload["answers"]):
        s.append(P(f"{topic}: {text}"))
        s.append(Spacer(1, 3))
    s.append(P("What should I do next?", h2))
    for step in next_steps(payload["category"]):
        s.append(P("- " + step))
        s.append(Spacer(1, 2))
    s.append(P("Limitations", h2))
    s.append(P(LIMITS, small))

    doc.build(s)
    return buf.getvalue()
