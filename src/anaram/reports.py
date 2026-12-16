from __future__ import annotations

import datetime as dt
import io
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import arabic_reshaper
from bidi.algorithm import get_display
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import textwrap
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from anaram.analytics import compute_province_dossier
from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_events import load_events_summary
from anaram.nlp_summaries import summarize_event, summarize_period, summarize_province

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
LOGO_PATH = STATIC_DIR / "anaram-logo.png"
_PERSIAN_RE = re.compile(r"[\u0600-\u06ff]")

_FONT_CANDIDATES = [
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Tahoma.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/vazir/Vazirmatn-Regular.ttf",
]


def _find_unicode_font() -> Optional[str]:
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            return p
    return None


def _shape_rtl(text: str) -> str:
    """Reshape Persian/Arabic script into visual glyph order for ReportLab and matplotlib."""
    if not text or not _PERSIAN_RE.search(text):
        return text
    try:
        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


def _render_chart_png(spec: Dict[str, Any]) -> Optional[bytes]:
    """Render a Chart.js-compatible spec dict into a crisp PNG image using matplotlib."""
    labels = spec.get("labels") or []
    datasets = spec.get("datasets") or []
    if not labels or not datasets:
        return None

    font_path = _find_unicode_font()
    if font_path:
        from matplotlib import font_manager

        font_manager.fontManager.addfont(font_path)
        prop = font_manager.FontProperties(fname=font_path)
        plt.rcParams["font.family"] = prop.get_name()

    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=160)
    fig.patch.set_facecolor("#FFFBF2")
    ax.set_facecolor("#FFFFFF")

    chart_type = spec.get("type", "bar")
    shaped_labels = [_shape_rtl(str(l))[:26] for l in labels]
    x = list(range(len(shaped_labels)))
    palette = ["#B46A72", "#2D3A47", "#A8B58A", "#A9B7C6", "#8D4951"]

    if chart_type == "line":
        for i, ds in enumerate(datasets[:4]):
            color = ds.get("borderColor") or palette[i % len(palette)]
            data = [float(v or 0) for v in (ds.get("data") or [])]
            ax.plot(x[: len(data)], data, marker="o", linewidth=2.2, color=color, label=_shape_rtl(str(ds.get("label", ""))))
            if len(datasets) == 1:
                ax.fill_between(x[: len(data)], data, alpha=0.14, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(shaped_labels, rotation=28 if len(x) > 7 else 0, ha="right", fontsize=8.5, color="#2D3A47")
    else:
        n_ds = min(len(datasets), 3)
        width = 0.72 / max(1, n_ds)
        use_horiz = any(len(str(l)) > 11 for l in labels) and n_ds == 1
        if use_horiz:
            ds = datasets[0]
            data = [float(v or 0) for v in (ds.get("data") or [])]
            bg = ds.get("backgroundColor")
            bar_colors = bg if isinstance(bg, list) and len(bg) >= len(data) else "#B46A72"
            ax.barh(x[: len(data)], data, color=bar_colors, height=0.62)
            ax.set_yticks(x[: len(data)])
            ax.set_yticklabels(shaped_labels[: len(data)], fontsize=8.5, color="#2D3A47")
            ax.invert_yaxis()
        else:
            for i, ds in enumerate(datasets[:n_ds]):
                data = [float(v or 0) for v in (ds.get("data") or [])]
                offset = (i - (n_ds - 1) / 2.0) * width
                bg = ds.get("backgroundColor")
                c = bg if isinstance(bg, str) else palette[i % len(palette)]
                ax.bar([xi + offset for xi in x[: len(data)]], data, width=width, color=c, label=_shape_rtl(str(ds.get("label", ""))))
            ax.set_xticks(x)
            ax.set_xticklabels(shaped_labels, rotation=28 if len(x) > 6 else 0, ha="right", fontsize=8.5, color="#2D3A47")

    title = spec.get("title") or ""
    if title:
        ax.set_title(_shape_rtl(str(title)), fontsize=10.5, fontweight="bold", color="#2D3A47", pad=10)
    if len(datasets) > 1:
        ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#A9B7C6")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    return buf.getvalue()


def _set_docx_rtl(paragraph) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    bidi = OxmlElement("w:bidi")
    bidi.set(qn("w:val"), "1")
    pPr.append(bidi)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT


def build_report_payload(
    scope: str = "custom",
    title: str = "",
    answer_text: str = "",
    province: Optional[str] = None,
    event_id: Optional[str] = None,
    start_year: int = 2014,
    end_year: int = 2026,
    outlet: Optional[str] = None,
    charts: Optional[List[Dict[str, Any]]] = None,
    citations: Optional[List[Dict[str, Any]]] = None,
    prepared_for: str = "Anaram Researcher Pro",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    """Assemble structured content, charts, metrics, and citations for PDF/Word Policy Brief generation."""
    chart_list: List[Dict[str, Any]] = list(charts or [])
    cite_list: List[Dict[str, Any]] = list(citations or [])
    metrics: List[Tuple[str, str]] = []
    body_text = answer_text.strip()
    report_title = title.strip()

    if scope == "province" and province:
        dos = compute_province_dossier(province=province, data_dir=data_dir, start_year=start_year, end_year=end_year)
        ps = summarize_province(province=province, start_year=start_year, end_year=end_year, data_dir=data_dir)
        report_title = report_title or f"Anaram Policy Brief — {dos['province_en']} ({dos['province_fa']}) {start_year}–{end_year}"
        body_text = body_text or ps["summary_fa"]
        chart_list = chart_list or [dos["timeline_chart"]]
        cite_list = cite_list or ps.get("citations", [])
        metrics = [
            ("Province", f"{dos['province_en']} ({dos['province_fa']})"),
            ("Total Archived Reports", f"{dos['total_articles']:,}"),
            ("Republic Era (2014–Aug 2021)", f"{dos['pre_2021']:,}"),
            ("Post-Aug 2021 (2021–2026)", f"{dos['post_2021']:,}"),
            ("Annual Rate Shift", f"{dos['era_rate_shift_pct']:+.1f}%"),
            ("Summary Generator", ps.get("generator", "grounded")),
        ]
    elif scope == "event" and event_id:
        es = summarize_event(event_id=event_id, data_dir=data_dir)
        ev_all = load_events_summary(data_dir=data_dir) or {}
        ev = next((e for e in ev_all.get("events", []) if e["event_id"] == event_id), {})
        report_title = report_title or f"Anaram Cross-Outlet Event Brief — {es['start_date']}"
        body_text = body_text or es["summary_fa"]
        cite_list = cite_list or es.get("citations", [])
        metrics = [
            ("Event Period", f"{es['start_date']} to {es['end_date']}"),
            ("First Outlet to Report", str(es.get("first_outlet_fa", ""))),
            ("Outlets Covering", str(ev.get("outlet_count", "—"))),
            ("Total Reports", str(ev.get("article_count", "—"))),
        ]
    elif scope == "period":
        ps = summarize_period(start_year=start_year, end_year=end_year, outlet=outlet, data_dir=data_dir)
        report_title = report_title or f"Anaram Media Intelligence Brief ({start_year}–{end_year})"
        body_text = body_text or ps["summary_fa"]
        cite_list = cite_list or ps.get("citations", [])
        metrics = [
            ("Period", f"{start_year}–{end_year}"),
            ("Outlet Filter", outlet or "All 7 Outlets"),
            ("Matching Articles", f"{ps['total_articles']:,}"),
            ("Summary Generator", ps.get("generator", "grounded")),
        ]
    else:
        report_title = report_title or "Anaram (آنارام) Research & Policy Brief"
        metrics = [
            ("Time Span", f"{start_year}–{end_year}"),
            ("Generated On", dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")),
            ("Sources Cited", str(len(cite_list))),
        ]

    return {
        "title": report_title,
        "prepared_for": prepared_for,
        "generated_at": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "body_text": body_text or "No summary content supplied.",
        "metrics": metrics,
        "charts": chart_list[:3],
        "citations": cite_list[:15],
    }


def generate_policy_brief_docx(payload: Dict[str, Any]) -> bytes:
    """Render an editorial Word (.docx) Policy Brief with logo, RTL Persian support, charts & APA citations."""
    doc = Document()

    # Header with logo & brand title
    if LOGO_PATH.exists():
        p_logo = doc.add_paragraph()
        p_logo.add_run().add_picture(str(LOGO_PATH), width=Inches(0.8))

    h = doc.add_heading(payload["title"], level=0)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x2D, 0x3A, 0x47)

    meta_p = doc.add_paragraph()
    meta_run = meta_p.add_run(
        f"آنارام (Anaram) Afghan Persian Media Intelligence · Prepared for: {payload['prepared_for']} · {payload['generated_at']}"
    )
    meta_run.font.size = Pt(9.5)
    meta_run.font.color.rgb = RGBColor(0x58, 0x68, 0x77)

    # Metrics summary table
    if payload.get("metrics"):
        doc.add_heading("Key Intelligence Metrics", level=1)
        tbl = doc.add_table(rows=1, cols=2)
        tbl.style = "Light Grid Accent 1"
        hdr = tbl.rows[0].cells
        hdr[0].text = "Indicator"
        hdr[1].text = "Value"
        for k, v in payload["metrics"]:
            row = tbl.add_row().cells
            row[0].text = str(k)
            row[1].text = str(v)

    # Executive Summary / Analysis
    doc.add_heading("Executive Analysis & Synthesis", level=1)
    for para_text in payload["body_text"].split("\n"):
        clean = para_text.strip()
        if not clean:
            continue
        p = doc.add_paragraph(clean)
        if _PERSIAN_RE.search(clean):
            _set_docx_rtl(p)

    # Embedded Charts
    rendered_charts = [(_c, _render_chart_png(_c)) for _c in payload.get("charts", [])]
    rendered_charts = [(c, b) for c, b in rendered_charts if b]
    if rendered_charts:
        doc.add_heading("Data Visualizations", level=1)
        for spec, png_bytes in rendered_charts:
            doc.add_picture(io.BytesIO(png_bytes), width=Inches(6.2))
            cap = doc.add_paragraph(str(spec.get("title") or ""))
            cap.runs[0].font.size = Pt(8.5)
            cap.runs[0].font.color.rgb = RGBColor(0x58, 0x68, 0x77)

    # Citations Appendix
    if payload.get("citations"):
        doc.add_heading("Verifiable Archival Citations (Wayback Machine)", level=1)
        for idx, c in enumerate(payload["citations"], start=1):
            outlet = c.get("outlet", "")
            date_g = c.get("date_gregorian") or c.get("date") or ""
            title = c.get("title", "")
            url = c.get("wayback_url") or c.get("url") or ""
            p = doc.add_paragraph(f"[{idx}] {outlet} ({date_g}). {title}. {url}")
            p.runs[0].font.size = Pt(9.5)

    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def generate_policy_brief_pdf(payload: Dict[str, Any]) -> bytes:
    """Render an editorial multi-page A4 PDF Policy Brief with Unicode Persian shaping, charts & citations."""
    font_path = _find_unicode_font()
    if font_path:
        from matplotlib import font_manager

        font_manager.fontManager.addfont(font_path)
        prop = font_manager.FontProperties(fname=font_path)
        plt.rcParams["font.family"] = prop.get_name()

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # Page 1: Cover Header, Key Metrics & Executive Analysis
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
        fig.patch.set_facecolor("#FFFBF2")
        ax = fig.add_axes([0.06, 0.05, 0.88, 0.90])
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        # Header accent bar
        ax.add_patch(plt.Rectangle((0, 0.965), 1.0, 0.012, color="#B46A72", transform=ax.transAxes))

        if LOGO_PATH.exists():
            try:
                logo_ax = fig.add_axes([0.06, 0.86, 0.09, 0.075])
                logo_ax.imshow(mpimg.imread(str(LOGO_PATH)))
                logo_ax.axis("off")
            except Exception:
                pass

        ax.text(
            0.12,
            0.93,
            _shape_rtl(payload["title"])[:85],
            fontsize=14.5,
            fontweight="bold",
            color="#2D3A47",
            va="top",
        )
        ax.text(
            0.12,
            0.895,
            _shape_rtl(f"Anaram (آنارام) Policy Brief · Prepared for: {payload['prepared_for']} · {payload['generated_at']}"),
            fontsize=8.5,
            color="#586877",
            va="top",
        )

        y = 0.845
        if payload.get("metrics"):
            ax.text(0.0, y, "KEY INTELLIGENCE METRICS", fontsize=9.5, fontweight="bold", color="#B46A72", va="top")
            y -= 0.025
            for k, v in payload["metrics"][:6]:
                ax.add_patch(plt.Rectangle((0, y - 0.024), 1.0, 0.026, color="#FFFFFF", ec="#E4DCD0", lw=0.6))
                ax.text(0.015, y - 0.011, _shape_rtl(str(k)), fontsize=8.5, fontweight="bold", color="#2D3A47", va="center")
                ax.text(0.42, y - 0.011, _shape_rtl(str(v))[:62], fontsize=8.5, color="#2D3A47", va="center")
                y -= 0.029
            y -= 0.02

        ax.text(0.0, y, "EXECUTIVE ANALYSIS & SYNTHESIS", fontsize=9.5, fontweight="bold", color="#B46A72", va="top")
        y -= 0.028

        for raw_line in payload["body_text"].split("\n"):
            clean = raw_line.strip()
            if not clean:
                y -= 0.012
                continue
            is_fa = bool(_PERSIAN_RE.search(clean))
            wrapped = textwrap.wrap(clean, width=78 if is_fa else 88)
            for wline in wrapped:
                if y < 0.07:
                    break
                if is_fa:
                    ax.text(0.99, y, _shape_rtl(wline), fontsize=9.2, color="#2D3A47", ha="right", va="top")
                else:
                    ax.text(0.01, y, wline, fontsize=9.2, color="#2D3A47", ha="left", va="top")
                y -= 0.024
            if y < 0.07:
                break

        ax.text(0.5, 0.015, "Generated by آنارام (Anaram) — Afghan Persian Media Intelligence Platform", fontsize=7.5, color="#586877", ha="center")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Embedded Charts + Verifiable Archival Citations Appendix
        rendered_charts = [(_c, _render_chart_png(_c)) for _c in payload.get("charts", [])]
        rendered_charts = [(c, b) for c, b in rendered_charts if b]

        fig2 = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig2.patch.set_facecolor("#FFFBF2")
        ax2 = fig2.add_axes([0.06, 0.05, 0.88, 0.90])
        ax2.axis("off")
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.add_patch(plt.Rectangle((0, 0.975), 1.0, 0.01, color="#2D3A47", transform=ax2.transAxes))

        y2 = 0.955
        if rendered_charts:
            ax2.text(0.0, y2, "DATA VISUALIZATIONS", fontsize=9.5, fontweight="bold", color="#B46A72", va="top")
            y2 -= 0.03
            for spec, png_bytes in rendered_charts[:2]:
                img = mpimg.imread(io.BytesIO(png_bytes), format="png")
                c_ax = fig2.add_axes([0.07, max(0.36, y2 - 0.30), 0.86, 0.28])
                c_ax.imshow(img)
                c_ax.axis("off")
                y2 -= 0.32

        if payload.get("citations"):
            ax2.text(0.0, max(0.34, y2), "VERIFIABLE ARCHIVAL CITATIONS (WAYBACK MACHINE)", fontsize=9.5, fontweight="bold", color="#B46A72", va="top")
            yc = max(0.34, y2) - 0.028
            for idx, c in enumerate(payload["citations"][:10], start=1):
                if yc < 0.05:
                    break
                outlet = c.get("outlet", "")
                date_g = c.get("date_gregorian") or c.get("date") or ""
                title = str(c.get("title", ""))[:85]
                url = str(c.get("wayback_url") or c.get("url") or "")[:92]
                ax2.text(0.01, yc, _shape_rtl(f"[{idx}] {outlet} ({date_g}) — {title}"), fontsize=8.0, color="#2D3A47", va="top")
                yc -= 0.019
                if url:
                    ax2.text(0.03, yc, url, fontsize=7.0, color="#586877", va="top")
                    yc -= 0.020

        pdf.savefig(fig2)
        plt.close(fig2)

    return buf.getvalue()
