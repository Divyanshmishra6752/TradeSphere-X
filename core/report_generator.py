
from io import BytesIO
from datetime import datetime
from zoneinfo import ZoneInfo
import math
from xml.sax.saxutils import escape

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# ==========================================================
# 1. REPORT CONFIGURATION
# ==========================================================

IST = ZoneInfo("Asia/Kolkata")

NAVY = colors.HexColor("#17324D")
BLUE = colors.HexColor("#1976D2")
LIGHT_BLUE = colors.HexColor("#EAF4FC")
PALE_BLUE = colors.HexColor("#F5F9FD")
GREY = colors.HexColor("#64788B")
LIGHT_GREY = colors.HexColor("#E5EDF4")
DARK = colors.HexColor("#263746")


# ==========================================================
# 2. SAFE VALUE HELPERS
# ==========================================================

def safe_number(value):

    try:

        if value is None:
            return None

        number = float(value)

        if not math.isfinite(number):
            return None

        return number

    except (TypeError, ValueError, OverflowError):

        return None


def format_number(value, decimals=2):

    number = safe_number(value)

    if number is None:
        return "N/A"

    return f"{number:,.{decimals}f}"


def format_currency(value, currency="INR"):

    number = safe_number(value)

    if number is None:
        return "N/A"

    currency = str(currency or "INR").upper()

    return f"{currency} {number:,.2f}"


def format_percentage(value):

    number = safe_number(value)

    if number is None:
        return "N/A"

    return f"{number:+.2f}%"


def clean_text(value):

    """
    Safely convert external values into ReportLab-compatible text.

    HTML escaping prevents company names, descriptions and other
    external values from breaking Paragraph markup.
    """

    if value is None:
        return "N/A"

    try:

        missing = pd.isna(value)

        if isinstance(missing, (bool, type(pd.NA))) and missing is True:
            return "N/A"

    except (TypeError, ValueError):
        pass

    if isinstance(value, float) and not math.isfinite(value):
        return "N/A"

    text = str(value).strip()

    if not text or text.lower() in ("nan", "none", "nat", "<na>"):
        return "N/A"

    return escape(text)


# ==========================================================
# 3. PDF STYLES
# ==========================================================

def create_report_styles():

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="ReportTitleCustom",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=21,
            leading=27,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=5
        )
    )

    styles.add(
        ParagraphStyle(
            name="ReportSubtitleCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=14,
            textColor=GREY,
            spaceAfter=12
        )
    )

    styles.add(
        ParagraphStyle(
            name="SectionHeadingCustom",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            textColor=BLUE,
            spaceBefore=13,
            spaceAfter=7
        )
    )

    styles.add(
        ParagraphStyle(
            name="BodyCustom",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=13,
            textColor=DARK,
            spaceAfter=5
        )
    )

    styles.add(
        ParagraphStyle(
            name="SmallCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=7,
            leading=10,
            textColor=GREY
        )
    )

    styles.add(
        ParagraphStyle(
            name="TableHeaderCustom",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7,
            leading=9,
            textColor=colors.white
        )
    )

    styles.add(
        ParagraphStyle(
            name="TableCellCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=7,
            leading=9,
            textColor=DARK
        )
    )

    styles.add(
        ParagraphStyle(
            name="TableCellSmallCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=6.3,
            leading=8,
            textColor=DARK
        )
    )

    styles.add(
        ParagraphStyle(
            name="HighlightCustom",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=14,
            textColor=NAVY
        )
    )

    return styles


# ==========================================================
# 4. PAGE HEADER AND FOOTER
# ==========================================================

def draw_page_header_footer(canvas, document):

    canvas.saveState()

    page_width, page_height = A4

    canvas.setStrokeColor(LIGHT_GREY)
    canvas.setLineWidth(0.7)

    canvas.line(
        18 * mm,
        page_height - 15 * mm,
        page_width - 18 * mm,
        page_height - 15 * mm
    )

    canvas.setFont("Helvetica-Bold", 8)
    canvas.setFillColor(NAVY)

    canvas.drawString(
        18 * mm,
        page_height - 11 * mm,
        "TRADESPHERE X"
    )

    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(GREY)

    canvas.drawRightString(
        page_width - 18 * mm,
        page_height - 11 * mm,
        "EQUITY RESEARCH | CCA REPORT"
    )

    canvas.setStrokeColor(LIGHT_GREY)

    canvas.line(
        18 * mm,
        14 * mm,
        page_width - 18 * mm,
        14 * mm
    )

    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(GREY)

    canvas.drawString(
        18 * mm,
        9 * mm,
        "Educational research report | Not investment advice"
    )

    canvas.drawRightString(
        page_width - 18 * mm,
        9 * mm,
        f"Page {document.page}"
    )

    canvas.restoreState()


# ==========================================================
# 5. TABLE GENERATOR
# ==========================================================

def create_pdf_table(
    headers,
    rows,
    col_widths=None,
    font_size=7
):

    styles = create_report_styles()

    header_style = styles["TableHeaderCustom"]

    cell_style = (
        styles["TableCellSmallCustom"]
        if font_size < 7
        else styles["TableCellCustom"]
    )

    data = [
        [
            Paragraph(clean_text(header), header_style)
            for header in headers
        ]
    ]

    for row in rows:

        formatted_row = []

        for value in row:

            formatted_row.append(
                Paragraph(
                    clean_text(value),
                    cell_style
                )
            )

        data.append(formatted_row)

    table = Table(
        data,
        colWidths=col_widths,
        repeatRows=1,
        hAlign="LEFT"
    )

    table.setStyle(
        TableStyle([

            ("BACKGROUND", (0, 0), (-1, 0), NAVY),

            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),

            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),

            ("LEFTPADDING", (0, 0), (-1, -1), 6),

            ("RIGHTPADDING", (0, 0), (-1, -1), 6),

            ("TOPPADDING", (0, 0), (-1, -1), 6),

            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),

            ("GRID", (0, 0), (-1, -1), 0.35, LIGHT_GREY),

            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                colors.white,
                PALE_BLUE
            ])

        ])
    )

    return table


# ==========================================================
# 6. COMPANY COMPARISON TABLE
# ==========================================================

def build_company_comparison_table(report, currency):

    comparison = report.get("comparison_table")

    if not isinstance(comparison, pd.DataFrame):
        return None

    if comparison.empty:
        return None

    columns = [
        "Company",
        "Symbol",
        "Role",
        "P/E",
        "P/B",
        "EV/EBITDA",
        "EV/Revenue",
        "Market Cap",
        "Current Price"
    ]

    available_columns = [
        column
        for column in columns
        if column in comparison.columns
    ]

    if not available_columns:
        return None

    rows = []

    for _, record in comparison.iterrows():

        row = []

        for column in available_columns:

            value = record.get(column)

            if column in [
                "P/E",
                "P/B",
                "EV/EBITDA",
                "EV/Revenue"
            ]:

                row.append(format_number(value))

            elif column in ["Market Cap", "Current Price"]:

                row.append(format_currency(value, currency))

            else:

                row.append(clean_text(value))

        rows.append(row)

    widths = {
        "Company": 30 * mm,
        "Symbol": 17 * mm,
        "Role": 13 * mm,
        "P/E": 13 * mm,
        "P/B": 13 * mm,
        "EV/EBITDA": 18 * mm,
        "EV/Revenue": 18 * mm,
        "Market Cap": 28 * mm,
        "Current Price": 23 * mm
    }

    return create_pdf_table(
        available_columns,
        rows,
        col_widths=[
            widths[column]
            for column in available_columns
        ],
        font_size=6.3
    )


# ==========================================================
# 7. VALUATION MULTIPLES TABLE
# ==========================================================

def build_median_table(report, currency):

    median_table = report.get("median_table")

    if not isinstance(median_table, pd.DataFrame):
        return None

    if median_table.empty:
        return None

    rows = []

    for _, record in median_table.iterrows():

        rows.append([

            clean_text(
                record.get("Valuation Multiple")
            ),

            format_number(
                record.get("Target Multiple")
            ),

            format_number(
                record.get("Peer Median")
            ),

            format_currency(
                record.get("Implied Share Price"),
                currency
            )

        ])

    return create_pdf_table(
        [
            "Valuation Multiple",
            "Target Multiple",
            "Peer Median",
            "Implied Share Price"
        ],
        rows,
        col_widths=[
            40 * mm,
            35 * mm,
            35 * mm,
            55 * mm
        ]
    )


# ==========================================================
# 8. IMPLIED VALUATION TABLE
# ==========================================================

def build_valuation_table(report, currency):

    valuation_table = report.get("valuation_table")

    if not isinstance(valuation_table, pd.DataFrame):
        return None

    if valuation_table.empty:
        return None

    rows = []

    for _, record in valuation_table.iterrows():

        rows.append([

            clean_text(
                record.get("Valuation Method")
            ),

            format_currency(
                record.get("Implied Share Price"),
                currency
            ),

            format_currency(
                record.get("Current Share Price"),
                currency
            ),

            format_percentage(
                record.get("Upside / Downside (%)")
            )

        ])

    return create_pdf_table(
        [
            "Valuation Method",
            "Implied Price",
            "Current Price",
            "Upside / Downside"
        ],
        rows,
        col_widths=[
            40 * mm,
            45 * mm,
            45 * mm,
            45 * mm
        ]
    )


# ==========================================================
# 9. SUMMARY SECTION
# ==========================================================

def build_summary_section(report, styles):

    summary = report.get("summary", {})

    if not isinstance(summary, dict):
        summary = {}

    currency = report.get(
        "target", {}
    ).get("currency", "INR")

    summary_rows = [

        [
            "Target Company",
            clean_text(summary.get("Target Company"))
        ],

        [
            "Target Symbol",
            clean_text(summary.get("Target Symbol"))
        ],

        [
            "Peers Analysed",
            clean_text(summary.get("Peers Analysed"))
        ],

        [
            "Failed Peers",
            clean_text(summary.get("Failed Peers"))
        ],

        [
            "Current Share Price",
            format_currency(
                summary.get("Current Share Price"),
                currency
            )
        ],

        [
            "Average Implied Share Price",
            format_currency(
                summary.get("Average Implied Share Price"),
                currency
            )
        ],

        [
            "Median Implied Share Price",
            format_currency(
                summary.get("Median Implied Share Price"),
                currency
            )
        ],

        [
            "Average Upside / Downside",
            format_percentage(
                summary.get("Average Upside / Downside")
            )
        ],

        [
            "Median Upside / Downside",
            format_percentage(
                summary.get("Median Upside / Downside")
            )
        ]

    ]

    rows = []

    for label, value in summary_rows:

        rows.append([

            Paragraph(
                f"<b>{clean_text(label)}</b>",
                styles["TableCellCustom"]
            ),

            Paragraph(
                clean_text(value),
                styles["TableCellCustom"]
            )

        ])

    table = Table(
        rows,
        colWidths=[
            65 * mm,
            100 * mm
        ]
    )

    table.setStyle(
        TableStyle([

            ("BACKGROUND", (0, 0), (0, -1), LIGHT_BLUE),

            ("BACKGROUND", (1, 0), (1, -1), colors.white),

            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),

            ("GRID", (0, 0), (-1, -1), 0.4, LIGHT_GREY),

            ("LEFTPADDING", (0, 0), (-1, -1), 8),

            ("RIGHTPADDING", (0, 0), (-1, -1), 8),

            ("TOPPADDING", (0, 0), (-1, -1), 7),

            ("BOTTOMPADDING", (0, 0), (-1, -1), 7)

        ])
    )

    return table


# ==========================================================
# 10. ASSUMPTIONS SECTION
# ==========================================================

def build_assumptions_section(report, styles):

    assumptions = report.get("assumptions", {})

    if not isinstance(assumptions, dict):
        return []

    elements = []

    for heading, description in assumptions.items():

        elements.append(
            Paragraph(
                f"<b>{clean_text(heading)}</b>",
                styles["BodyCustom"]
            )
        )

        elements.append(
            Paragraph(
                clean_text(description),
                styles["SmallCustom"]
            )
        )

        elements.append(Spacer(1, 4))

    return elements


# ==========================================================
# 11. FAILED PEERS SECTION
# ==========================================================

def build_failed_peers_section(report):

    failed_peers = report.get("failed_peers", [])

    if not isinstance(failed_peers, (list, tuple)):
        return None

    if not failed_peers:
        return None

    rows = []

    for item in failed_peers:

        if not isinstance(item, dict):
            continue

        rows.append([

            clean_text(item.get("Company")),

            clean_text(item.get("Reason"))

        ])

    if not rows:
        return None

    return create_pdf_table(
        [
            "Company",
            "Retrieval Error"
        ],
        rows,
        col_widths=[
            35 * mm,
            130 * mm
        ]
    )


# ==========================================================
# 12. MAIN PDF REPORT GENERATOR
# ==========================================================

def generate_cca_pdf_report(report):

    """
    Generate a professional Comparable Company Analysis PDF.

    Parameters
    ----------
    report : dict
        Output dictionary returned by
        generate_comparable_company_report().

    Returns
    -------
    bytes
        PDF file bytes suitable for Streamlit download_button.
    """

    if not isinstance(report, dict):
        raise ValueError(
            "A valid CCA report dictionary is required."
        )

    target = report.get("target")

    if not isinstance(target, dict):
        raise ValueError(
            "Target company information is missing."
        )

    summary = report.get("summary")

    if not isinstance(summary, dict):
        raise ValueError(
            "CCA summary information is missing."
        )

    target_name = clean_text(
        target.get("company_name")
    )

    target_symbol = clean_text(
        target.get("symbol")
    )

    currency = clean_text(
        target.get("currency", "INR")
    )

    retrieved_at = clean_text(
        target.get("retrieved_at")
    )

    report_time = datetime.now(IST).strftime(
        "%d %B %Y, %H:%M IST"
    )

    styles = create_report_styles()

    buffer = BytesIO()

    document = SimpleDocTemplate(

        buffer,

        pagesize=A4,

        rightMargin=18 * mm,

        leftMargin=18 * mm,

        topMargin=23 * mm,

        bottomMargin=21 * mm,

        title=f"CCA Report - {target_symbol}",

        author="TradeSphere X",

        subject="Comparable Company Analysis"

    )

    story = []

    # ------------------------------------------------------
    # COVER / TITLE
    # ------------------------------------------------------

    story.append(
        Paragraph(
            "Comparable Company Analysis",
            styles["ReportTitleCustom"]
        )
    )

    story.append(
        Paragraph(
            "Relative valuation research report | TradeSphere X",
            styles["ReportSubtitleCustom"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Company:</b> {target_name} "
            f"({target_symbol})",
            styles["BodyCustom"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Sector:</b> {clean_text(target.get('sector'))}",
            styles["BodyCustom"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Industry:</b> {clean_text(target.get('industry'))}",
            styles["BodyCustom"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Reporting Currency:</b> {currency}",
            styles["BodyCustom"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Report Generated:</b> {report_time}",
            styles["BodyCustom"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Financial Data Retrieved:</b> {retrieved_at}",
            styles["BodyCustom"]
        )
    )

    story.append(Spacer(1, 8))

    # ------------------------------------------------------
    # EXECUTIVE SUMMARY
    # ------------------------------------------------------

    story.append(
        Paragraph(
            "1. Executive Summary",
            styles["SectionHeadingCustom"]
        )
    )

    story.append(
        build_summary_section(
            report,
            styles
        )
    )

    story.append(Spacer(1, 8))

    # ------------------------------------------------------
    # COMPANY FINANCIAL INFORMATION
    # ------------------------------------------------------

    story.append(
        Paragraph(
            "2. Target Company Financial Information",
            styles["SectionHeadingCustom"]
        )
    )

    financial_rows = [

        [
            "Current Share Price",
            format_currency(
                target.get("current_price"),
                currency
            )
        ],

        [
            "Market Capitalisation",
            format_currency(
                target.get("market_cap"),
                currency
            )
        ],

        [
            "Enterprise Value",
            format_currency(
                target.get("enterprise_value"),
                currency
            )
        ],

        [
            "Revenue",
            format_currency(
                target.get("revenue"),
                currency
            )
        ],

        [
            "EBITDA",
            format_currency(
                target.get("ebitda"),
                currency
            )
        ],

        [
            "Net Debt",
            format_currency(
                target.get("net_debt"),
                currency
            )
        ],

        [
            "EPS",
            format_number(
                target.get("eps")
            )
        ],

        [
            "Book Value Per Share",
            format_number(
                target.get("book_value_per_share")
            )
        ]

    ]

    financial_data = []

    for label, value in financial_rows:

        financial_data.append([

            Paragraph(
                f"<b>{clean_text(label)}</b>",
                styles["TableCellCustom"]
            ),

            Paragraph(
                clean_text(value),
                styles["TableCellCustom"]
            )

        ])

    financial_table = Table(
        financial_data,
        colWidths=[
            65 * mm,
            100 * mm
        ]
    )

    financial_table.setStyle(
        TableStyle([

            ("BACKGROUND", (0, 0), (0, -1), LIGHT_BLUE),

            ("GRID", (0, 0), (-1, -1), 0.4, LIGHT_GREY),

            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),

            ("LEFTPADDING", (0, 0), (-1, -1), 7),

            ("RIGHTPADDING", (0, 0), (-1, -1), 7),

            ("TOPPADDING", (0, 0), (-1, -1), 6),

            ("BOTTOMPADDING", (0, 0), (-1, -1), 6)

        ])
    )

    story.append(financial_table)

    # ------------------------------------------------------
    # PEER COMPARISON
    # ------------------------------------------------------

    story.append(
        Paragraph(
            "3. Comparable Company Analysis",
            styles["SectionHeadingCustom"]
        )
    )

    story.append(
        Paragraph(
            "The following table compares the target company "
            "with the selected peer companies using available "
            "valuation multiples and market information.",
            styles["BodyCustom"]
        )
    )

    comparison_table = build_company_comparison_table(
        report,
        currency
    )

    if comparison_table is not None:

        story.append(comparison_table)

    else:

        story.append(
            Paragraph(
                "Peer comparison data is unavailable.",
                styles["BodyCustom"]
            )
        )

    # ------------------------------------------------------
    # PEER MEDIAN MULTIPLES
    # ------------------------------------------------------

    story.append(
        Paragraph(
            "4. Peer Median Valuation Multiples",
            styles["SectionHeadingCustom"]
        )
    )

    median_table = build_median_table(
        report,
        currency
    )

    if median_table is not None:

        story.append(median_table)

    else:

        story.append(
            Paragraph(
                "Peer median valuation data is unavailable.",
                styles["BodyCustom"]
            )
        )

    # ------------------------------------------------------
    # IMPLIED VALUATION
    # ------------------------------------------------------

    story.append(
        Paragraph(
            "5. Implied Share Price and Valuation",
            styles["SectionHeadingCustom"]
        )
    )

    story.append(
        Paragraph(
            "Implied share prices are calculated using the "
            "available peer median multiples. Upside or downside "
            "is measured relative to the target company's "
            "retrieved current share price.",
            styles["BodyCustom"]
        )
    )

    valuation_table = build_valuation_table(
        report,
        currency
    )

    if valuation_table is not None:

        story.append(valuation_table)

    else:

        story.append(
            Paragraph(
                "Implied valuation data is unavailable.",
                styles["BodyCustom"]
            )
        )

    # ------------------------------------------------------
    # FAILED PEERS
    # ------------------------------------------------------

    failed_table = build_failed_peers_section(report)

    if failed_table is not None:

        story.append(
            Paragraph(
                "6. Peer Data Retrieval Issues",
                styles["SectionHeadingCustom"]
            )
        )

        story.append(
            Paragraph(
                "The following companies could not be fully "
                "processed. Their data was excluded from the "
                "peer valuation calculations.",
                styles["BodyCustom"]
            )
        )

        story.append(failed_table)

    # ------------------------------------------------------
    # ASSUMPTIONS AND LIMITATIONS
    # ------------------------------------------------------

    story.append(
        Paragraph(
            "7. Methodology, Assumptions and Limitations",
            styles["SectionHeadingCustom"]
        )
    )

    story.extend(
        build_assumptions_section(
            report,
            styles
        )
    )

    # ------------------------------------------------------
    # DISCLAIMER
    # ------------------------------------------------------

    story.append(Spacer(1, 10))

    disclaimer_data = [[

        Paragraph(
            "<b>IMPORTANT DISCLAIMER</b><br/><br/>"
            "This report is generated for educational and "
            "analytical purposes only. It is not investment "
            "advice, a recommendation to buy or sell securities, "
            "or a guarantee of future performance. Financial "
            "data retrieved from external providers may be "
            "delayed, incomplete or inaccurate. Peer selection, "
            "financial assumptions and valuation outputs require "
            "independent analyst review before any investment "
            "decision.",
            styles["BodyCustom"]
        )

    ]]

    disclaimer_table = Table(
        disclaimer_data,
        colWidths=[165 * mm]
    )

    disclaimer_table.setStyle(
        TableStyle([

            ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BLUE),

            ("BOX", (0, 0), (-1, -1), 0.8, BLUE),

            ("LEFTPADDING", (0, 0), (-1, -1), 10),

            ("RIGHTPADDING", (0, 0), (-1, -1), 10),

            ("TOPPADDING", (0, 0), (-1, -1), 9),

            ("BOTTOMPADDING", (0, 0), (-1, -1), 9)

        ])
    )

    story.append(disclaimer_table)

    # ------------------------------------------------------
    # BUILD PDF
    # ------------------------------------------------------

    document.build(

        story,

        onFirstPage=draw_page_header_footer,

        onLaterPages=draw_page_header_footer

    )

    pdf_bytes = buffer.getvalue()

    buffer.close()

    if not pdf_bytes.startswith(b"%PDF"):
        raise RuntimeError(
            "PDF generation failed."
        )

    return pdf_bytes
