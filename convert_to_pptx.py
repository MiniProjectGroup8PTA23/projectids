#!/usr/bin/env python3
"""
Convert presentation.html content to a PPTX file.
Recreates all 15 slides with matching editorial styling.
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
import copy

# ---- Palette (matching HTML) ----
BG = RGBColor(0xF7, 0xF3, 0xEC)      # warm paper
INK = RGBColor(0x1A, 0x1A, 0x1A)     # ink
MUTED = RGBColor(0x5A, 0x55, 0x4E)   # muted
ACCENT = RGBColor(0x8A, 0x3B, 0x0F)  # accent
ACCENT_LIGHT = RGBColor(0xD9, 0xB3, 0x8C)
BORDER = RGBColor(0xD8, 0xD3, 0xC8)
CARD = RGBColor(0xFF, 0xFF, 0xFF)
PAPER_FAINT = RGBColor(0xEE, 0xE8, 0xDD)

prs = Presentation()
prs.slide_width = Inches(13.333)   # 16:9
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

SW = prs.slide_width
SH = prs.slide_height

M_L = Inches(0.75)
M_R = Inches(0.75)
M_T = Inches(0.55)
M_B = Inches(0.55)
CONTENT_W = SW - M_L - M_R

def add_rect(slide, x, y, w, h, fill, line=None, line_w=None, shadow=False):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.fill.background()  # no fill
    else:
        shp.line.color.rgb = line
        shp.line.width = line_w or Pt(0.75)
    shp.shadow.inherit = False
    return shp

def add_text(slide, x, y, w, h, runs, size=14, color=INK, bold=False,
             align=PP_ALIGN.LEFT, font='Georgia', line_spacing=1.0,
             anchor=MSO_ANCHOR.TOP, space_after=4):
    """
    runs: list of paragraphs; each paragraph is list of (text, dict) run tuples,
          or a plain string.
    """
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0

    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        if isinstance(para, str):
            para = [(para, {})]
        for text, style in para:
            r = p.add_run()
            r.text = text
            f = r.font
            f.size = Pt(style.get('size', size))
            f.bold = style.get('bold', bold)
            f.italic = style.get('italic', False)
            f.name = style.get('font', font)
            f.color.rgb = style.get('color', color)
    return tb

def add_rule(slide, x, y, w, color=BORDER, weight=0.75):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, Pt(weight))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp

def add_accent_rule(slide, x, y, w, color=ACCENT, weight=1.0):
    return add_rule(slide, x, y, w, color=color, weight=weight)

def slide_bg(slide, color):
    # background fill
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color

def new_slide(bg=BG):
    s = prs.slides.add_slide(BLANK)
    slide_bg(s, bg)
    return s

def kicker(slide, text, y=Inches(0.55)):
    add_text(slide, M_L, y, CONTENT_W, Inches(0.35),
             [[(text, {'size': 11, 'color': MUTED, 'bold': True})]],
             align=PP_ALIGN.LEFT, font='Helvetica')
    # letter-spacing not directly supported; approximate with caps
    return y + Inches(0.42)

def title(slide, text, y, size=28, color=INK):
    add_text(slide, M_L, y, CONTENT_W, Inches(0.8),
             [[(text, {'size': size, 'bold': True, 'color': color})]],
             align=PP_ALIGN.LEFT, font='Helvetica')
    return y + Inches(0.85)

def sec_num(slide, n):
    tb = slide.shapes.add_textbox(SW - Inches(1.2), Inches(0.35), Inches(1.0), Inches(1.0))
    tf = tb.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r = p.add_run()
    r.text = str(n)
    f = r.font
    f.size = Pt(60)
    f.bold = True
    f.name = 'Helvetica'
    f.color.rgb = PAPER_FAINT

def footer(slide, left_text, right_text, n):
    y = SH - Inches(0.45)
    add_rule(slide, M_L, y - Inches(0.08), CONTENT_W, color=BORDER, weight=0.5)
    add_text(slide, M_L, y, Inches(4), Inches(0.3),
             [[(left_text, {'size': 10, 'color': MUTED})]], align=PP_ALIGN.LEFT, font='Helvetica')
    add_text(slide, SW - M_R - Inches(4), y, Inches(4), Inches(0.3),
             [[(right_text, {'size': 10, 'color': MUTED})]], align=PP_ALIGN.RIGHT, font='Helvetica')

def body(slide, items, y, size=14.5, color=RGBColor(0x33, 0x33, 0x33),
         space_after=10, line_spacing=1.0, font='Georgia', bold_lead=False):
    """
    items: list of (text, opts) or plain strings.
    opts: dict with 'bold', 'size', 'color', 'bullet' (bool), 'indent'
    """
    cur = y
    for item in items:
        if isinstance(item, str):
            item = (item, {})
        text, opts = item
        size_o = opts.get('size', size)
        bold_o = opts.get('bold', bold_lead)
        color_o = opts.get('color', color)
        bullet = opts.get('bullet', False)
        indent = opts.get('indent', 0)
        prefix = "•  " if bullet else ""
        full_w = CONTENT_W - Inches(indent)
        add_text(slide, M_L + Inches(indent), cur, full_w, Inches(1),
                 [[(prefix + text, {'size': size_o, 'bold': bold_o, 'color': color_o})]],
                 align=PP_ALIGN.LEFT, font=font, line_spacing=line_spacing, space_after=space_after)
        # estimate height
        est_lines = max(1, len(prefix + text) / (int(full_w / (size_o * 0.55))))
        cur += Inches(est_lines * size_o * line_spacing / 72.0 + space_after / 72.0 + 0.02)
    return cur

def callout(slide, y, label, text, w=CONTENT_W):
    box_w = w
    add_rect(slide, M_L, y, box_w, Inches(0.1), fill=CARD)  # placeholder
    # callout box
    cw = add_rect(slide, M_L, y, box_w, Inches(1.2), fill=RGBColor(0xF1, 0xEB, 0xE0))
    # accent left bar
    add_rect(slide, M_L, y, Inches(0.07), Inches(1.2), fill=ACCENT)
    add_text(slide, M_L + Inches(0.25), y + Inches(0.12), box_w - Inches(0.4), Inches(0.25),
             [[(label, {'size': 10, 'color': ACCENT, 'bold': True})]], font='Helvetica')
    add_text(slide, M_L + Inches(0.25), y + Inches(0.38), box_w - Inches(0.4), Inches(0.8),
             [[(text, {'size': 13, 'color': INK})]], font='Georgia', line_spacing=1.05)
    return y + Inches(1.4)

def eq(slide, y, label, formula, w=CONTENT_W):
    add_rect(slide, M_L, y, w, Inches(0.9), fill=RGBColor(0xFB, 0xF9, 0xF4))
    add_rect(slide, M_L, y, w, Inches(0.9), fill=RGBColor(0xFB, 0xF9, 0xF4), line=BORDER, line_w=Pt(0.5))
    add_text(slide, M_L + Inches(0.25), y + Inches(0.08), w - Inches(0.5), Inches(0.25),
             [[(label, {'size': 10, 'color': ACCENT, 'bold': True})]], font='Helvetica')
    add_text(slide, M_L + Inches(0.25), y + Inches(0.32), w - Inches(0.5), Inches(0.5),
             [[(formula, {'size': 15, 'bold': True, 'color': INK})]], font='Helvetica')
    return y + Inches(1.05)

def table(slide, y, rows, col_widths, row_height=0.32, header_fill=RGBColor(0xF1, 0xEB, 0xE0),
          header_color=INK, size=11):
    """rows: list of list of strings. First row is header."""
    n_rows = len(rows)
    n_cols = len(rows[0])
    total_w = sum(col_widths)
    shape = slide.shapes.add_table(n_rows, n_cols, M_L, y, Inches(total_w), Inches(row_height * n_rows))
    tbl = shape.table
    # disable default style banding
    tbl.first_row = False
    tbl.horz_banding = False
    for c, width in enumerate(col_widths):
        tbl.columns[c].width = Inches(width)
    for r in range(n_rows):
        tbl.rows[r].height = Inches(row_height)
        for c in range(n_cols):
            cell = tbl.cell(r, c)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = rows[r][c]
            f = run.font
            f.size = Pt(size)
            f.name = 'Georgia'
            if r == 0:
                f.bold = True
                f.color.rgb = header_color
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_fill
            else:
                f.color.rgb = INK
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(0xFB, 0xF9, 0xF4) if r % 2 == 0 else CARD
            # cell border
            tcPr = cell._tc.get_or_add_tcPr()
            for tag in ('a:lnL', 'a:lnR', 'a:lnT', 'a:lnB'):
                for el in tcPr.findall(qn(tag)):
                    tcPr.remove(el)
                ln = tcPr.makeelement(qn(tag), {'w': str(int(9525)), 'cap': 'flat'})
                fill = ln.makeelement(qn('a:solidFill'), {})
                clr = fill.makeelement(qn('a:srgbClr'), {'val': 'D8D3C8'})
                fill.append(clr)
                ln.append(fill)
                tcPr.append(ln)
    return y + Inches(row_height * n_rows)

def two_col(slide, y, left_items, right_items, size=13):
    half = (CONTENT_W - Inches(0.3)) / 2
    def make_runs(items):
        runs = []
        for t in items:
            if isinstance(t, tuple):
                text, bold = t
                runs.append([(text, {'size': size, 'bold': bold, 'color': INK})])
            else:
                runs.append([(t, {})])
        return runs
    add_text(slide, M_L, y, half, Inches(4.5),
             make_runs(left_items),
             align=PP_ALIGN.LEFT, font='Georgia', line_spacing=1.05, space_after=8)
    add_text(slide, M_L + half + Inches(0.3), y, half, Inches(4.5),
             make_runs(right_items),
             align=PP_ALIGN.LEFT, font='Georgia', line_spacing=1.05, space_after=8)
    return y + Inches(4.6)

# ============================================================
# SLIDE 1 — TITLE
# ============================================================
s = new_slide(bg=BG)
sec_num(s, 1)  # hidden on title via PAPER_FAINT, but we skip number on title
# Actually hide sec num on title:
add_text(s, M_L, Inches(1.0), CONTENT_W, Inches(0.4),
         [[("Group 4 · College of Engineering Kallooppara", {'size': 11, 'color': MUTED, 'bold': True})]],
         font='Helvetica')
add_text(s, M_L, Inches(1.5), CONTENT_W, Inches(2.2),
         [[("Efficient DDoS-Specific Online", {'size': 40, 'bold': True, 'color': INK})],
          [("Intrusion Detection with", {'size': 40, 'bold': True, 'color': INK})],
          [("Explainable Concept Drift Adaptation", {'size': 40, 'bold': True, 'color': INK})]],
         font='Helvetica', line_spacing=1.05, space_after=6)
add_accent_rule(s, M_L, Inches(3.9), Inches(2.0), weight=1.5)
add_text(s, M_L, Inches(4.2), CONTENT_W, Inches(1.2),
         [[("Project Phase 2 — First Presentation (40% Completion)", {'size': 18, 'color': MUTED})],
          [("S8 B.Tech Cyber Security · APJ Abdul Kalam Technological University", {'size': 14, 'color': MUTED})]],
         font='Georgia', line_spacing=1.3, space_after=4)
add_text(s, M_L, Inches(5.6), CONTENT_W, Inches(1.4),
         [[("Guide: Mr. Jaik Alex, Assistant Professor, CSE (Cyber Security)", {'size': 12, 'color': MUTED})],
          [("Members: Abhinandh Biju Mathew (PTA23CC002) · Amrutha Sivani T.B (PTA23CC015)", {'size': 12, 'color': MUTED})],
          [("Kartik Anil (PTA23CC036) · Sidharth Dileep (PTA23CC054)", {'size': 12, 'color': MUTED})],
          [("Date: 31 December 2026   |   Time: 25 minutes", {'size': 12, 'color': MUTED})]],
         font='Georgia', line_spacing=1.3, space_after=3)

# ============================================================
# SLIDE 2 — ABSTRACT
# ============================================================
s = new_slide()
sec_num(s, 1)
y = kicker(s, "Abstract")
y = title(s, "Abstract", y, size=26)
add_accent_rule(s, M_L, y, Inches(2.0)); y += Inches(0.25)
add_text(s, M_L, y, CONTENT_W, Inches(1.6),
         [[("This project builds an ", {'size': 14.5}),
           ("online Intrusion Detection System specialised for DDoS traffic.", {'size': 14.5, 'bold': True})],
          [("The detector learns incrementally from network flows processed in chronological order, behaving as it would on a live link.", {'size': 14.5})]],
         font='Georgia', line_spacing=1.15, space_after=10)
add_text(s, M_L, y + Inches(0.0), CONTENT_W, Inches(1.4),
         [[("To remain accurate as attack behaviour evolves, the system monitors for ", {'size': 14.5}),
           ("concept drift", {'size': 14.5, 'bold': True}),
           (", explains what changed through shifts in feature importance, and retrains only when drift is ", {'size': 14.5}),
           ("confirmed", {'size': 14.5, 'bold': True}),
           (" — after P ≥ 3 consecutive alarms, followed by a 5-batch cooldown. This persistence filter prevents needless retraining on short-lived traffic spikes.", {'size': 14.5})]],
         font='Georgia', line_spacing=1.15, space_after=10)
y = callout(s, y + Inches(0.2), "Key claim",
    "Detects and classifies four DDoS types (volumetric, protocol, application, reflection) using an adversarial game-theoretic HMM, reducing unnecessary model retraining by up to 80% compared to unconditional adaptation.")
footer(s, "Group 4 · Section 1 · Abstract", "31 December 2026", 1)

# ============================================================
# SLIDE 3 — PROBLEM & SOLUTION
# ============================================================
s = new_slide()
sec_num(s, 2)
y = kicker(s, "Problem Definition & Proposed Solution")
y = title(s, "The Problem", y, size=26)
add_accent_rule(s, M_L, y, Inches(1.8)); y += Inches(0.25)
y = body(s, [
    ("Concept drift: DDoS attack patterns change over time, degrading static models", {'bullet': True}),
    ("False adaptations: reacting to every statistical alarm causes unnecessary retraining cost and noise", {'bullet': True}),
    ("Binary limitation: most IDS only say “attack or not” — not which attack type", {'bullet': True}),
    ("Dependency bloat: existing solutions require river/scikit-learn/streamlit stacks", {'bullet': True}),
], y, size=13.5)
y += Inches(0.1)
y = title(s, "Proposed Solution", y, size=22)
add_accent_rule(s, M_L, y, Inches(2.2)); y += Inches(0.2)
rows = [
    ["Component", "Approach"],
    ["Detection", "6-state Gaussian HMM: BENIGN / PROBING / 4 attack types"],
    ["Classification", "Per-attack-type probability output, not just binary"],
    ["Adaptation trigger", "Game-theoretic threshold p* per attack type"],
    ["Confirmation", "Persistence gate: P ≥ 3 alarms + cooldown"],
    ["Moving target", "Random feature subspace per batch"],
    ["Stack", "NumPy/stdlib only — zero ML library dependencies"],
]
y = table(s, y, rows, [Inches(2.2), Inches(10.1)], row_height=0.42)
footer(s, "Section 2 · Problem & Solution", "2 / 15", 2)

# ============================================================
# SLIDE 4 — ARCHITECTURE
# ============================================================
s = new_slide()
sec_num(s, 3)
y = kicker(s, "System Architecture")
y = title(s, "System Architecture — Brief Overview", y, size=24)
add_accent_rule(s, M_L, y, Inches(2.6)); y += Inches(0.25)
boxes = [
    ("Network Traffic Stream", None),
    ("Module 4: IDS Engine (Sidharth)\nPreprocess + AGHMM Detector", None),
    ("Module 3: ML (Kartik)\nFeature Reducer + Online SGD Detector", None),
    ("Module 1: Drift (Abhinandh)\nFeature Importance Monitor + Confirmation Gate", None),
    ("Module 2: UI (Amrutha)\nTerminal Dashboard + HTML Report", None),
]
bx_w = CONTENT_W
bx_h = Inches(0.62)
gap = Inches(0.18)
cur_y = y
for i, (txt, _) in enumerate(boxes):
    add_rect(s, M_L, cur_y, bx_w, bx_h, fill=CARD, line=BORDER, line_w=Pt(0.75))
    add_text(s, M_L + Inches(0.15), cur_y + Inches(0.08), bx_w - Inches(0.3), bx_h - Inches(0.16),
             [[(txt, {'size': 12.5, 'bold': True, 'color': INK})]], font='Helvetica', line_spacing=1.0, space_after=0)
    if i < len(boxes) - 1:
        add_text(s, M_L + bx_w / 2 - Inches(0.15), cur_y + bx_h + Inches(0.02), Inches(0.3), Inches(0.2),
                 [[("▼", {'size': 14, 'color': MUTED})]], align=PP_ALIGN.CENTER)
    cur_y += bx_h + gap
y = cur_y + Inches(0.15)
y = eq(s, y, "Data flow per batch",
    "Raw flows → preprocess (normalise, binary label) → feature reduction (top-10 MI) → AGHMM detection → drift confirmation → online retraining → dashboard alert")
footer(s, "Section 3 · Architecture", "3 / 15", 3)

# ============================================================
# SLIDE 5 — HARDWARE
# ============================================================
s = new_slide()
sec_num(s, 4)
y = kicker(s, "Hardware Requirements")
y = title(s, "Hardware Requirements", y, size=26)
add_accent_rule(s, M_L, y, Inches(2.6)); y += Inches(0.25)
rows = [
    ["Component", "Minimum", "Recommended"],
    ["Processor", "Quad-core CPU (i5 / Ryzen 5, 2.0 GHz+)", "Core i7 / Ryzen 7"],
    ["Memory", "8 GB DDR4 RAM", "16 GB DDR4 RAM"],
    ["Storage", "20 GB free SSD", "50 GB free SSD (Parquet shards + checkpoints)"],
    ["Network", "1 Gbps Ethernet NIC", "1 Gbps+ for live capture"],
    ["GPU", "Optional (not used)", "Optional"],
]
y = table(s, y, rows, [Inches(2.2), Inches(4.6), Inches(5.5)], row_height=0.42)
y += Inches(0.2)
y = callout(s, y, "Note",
    "All computation runs on CPU via NumPy. No GPU required — the entire pipeline is lightweight enough to run on a standard laptop.")
footer(s, "Section 4 · Hardware", "4 / 15", 4)

# ============================================================
# SLIDE 6 — SOFTWARE
# ============================================================
s = new_slide()
sec_num(s, 5)
y = kicker(s, "Software Requirements & Technologies")
y = title(s, "Software Stack", y, size=24)
add_accent_rule(s, M_L, y, Inches(2.0)); y += Inches(0.25)
rows = [
    ["Layer", "Technology", "Purpose"],
    ["Language", "Python 3.10+ (3.11)", "Core implementation"],
    ["Numerical", "NumPy", "Array ops, HMM math, SGD, mutual information"],
    ["Data I/O", "CSV (stdlib)", "Flow file ingestion — no pandas"],
    ["Model", "Custom NumPy", "HMM, SGD logistic regression, MI selection"],
    ["Drift", "Custom NumPy", "UME_CDD importance monitor, persistence gate"],
    ["UI", "Terminal + HTML", "SOC dashboard — no streamlit"],
    ["Version Control", "Git + GitHub", "MiniProjectGroup8PTA23/projectids"],
]
y = table(s, y, rows, [Inches(2.0), Inches(4.2), Inches(6.1)], row_height=0.4)
y += Inches(0.2)
y = callout(s, y, "Dependency statement",
    "Zero river, scikit-learn, pandas, or streamlit. All modules implemented from scratch in NumPy/stdlib to guarantee the demo runs on any machine.")
footer(s, "Section 5 · Software", "5 / 15", 5)

# ============================================================
# SLIDE 7 — METHODOLOGY
# ============================================================
s = new_slide()
sec_num(s, 6)
y = kicker(s, "Implementation Methodology")
y = title(s, "Step-by-Step Pipeline", y, size=24)
add_accent_rule(s, M_L, y, Inches(2.2)); y += Inches(0.25)
steps = [
    "Data collection & preprocessing: load flow CSVs, normalise column names (79+ CIC-DDoS2019 aliases), binary labelling, clean Infinity/NaN, min-max scale to [0,1]",
    "Feature reduction: mutual information selection, top-k features, disk-cached reducer",
    "Online classification: NumPy SGD logistic regression, incremental learn_batch()",
    "AGHMM detection: 6-state Gaussian HMM, forward algorithm, Viterbi decoding, online transition adaptation",
    "Drift confirmation: Feature importance monitor + persistence gate (P ≥ 3 alarms + cooldown)",
    "Visualisation: Terminal dashboard with threat banner, metrics, audit log, HTML export",
]
y = body(s, [(t, {'bullet': True}) for t in steps], y, size=13)
y += Inches(0.1)
y = eq(s, y, "Game-theoretic threshold", "p* = C_adapt / (C_adapt + C_miss)")
y = eq(s, y, "Hedge weight update", "wᵢ(t+1) = wᵢ(t) · exp(−η · lossᵢ(t))")
footer(s, "Section 6 · Methodology", "6 / 15", 6)

# ============================================================
# SLIDE 8 — STATE MACHINE
# ============================================================
s = new_slide()
sec_num(s, 6)
y = kicker(s, "Implementation Methodology (cont.)")
y = title(s, "Detection State Machine", y, size=24)
add_accent_rule(s, M_L, y, Inches(2.4)); y += Inches(0.25)
states = ["WARMUP", "MONITOR", "ALARM", "CONFIRM", "ADAPT", "COOLDOWN"]
arrows = ["▶ (k batches)", "▶ P(attack) ≥ p*", "▶ sustained k times", "▶ model reset", "▶ cooldown"]
bx_w = Inches(1.9)
bx_h = Inches(0.7)
start_x = M_L
cur_x = start_x
for i, st in enumerate(states):
    fill = RGBColor(0xFD, 0xF6, 0xF0) if st == "WARMUP" else CARD
    line = ACCENT if st == "WARMUP" else BORDER
    add_rect(s, cur_x, y, bx_w, bx_h, fill=fill, line=line, line_w=Pt(1.0))
    add_text(s, cur_x, y + Inches(0.18), bx_w, Inches(0.4),
             [[(st, {'size': 13, 'bold': True, 'color': INK})]], align=PP_ALIGN.CENTER, font='Helvetica')
    if i < len(arrows):
        ax = cur_x + bx_w + Inches(0.12)
        add_text(s, ax, y + Inches(0.25), Inches(1.6), Inches(0.25),
                 [[(arrows[i], {'size': 10.5, 'color': MUTED})]], align=PP_ALIGN.CENTER, font='Helvetica')
        cur_x = ax + Inches(1.6)
y = y + bx_h + Inches(0.35)
add_text(s, M_L, y, CONTENT_W, Inches(0.9),
         [[("Transitions are driven by per-attack-type HMM probabilities and game-theoretic thresholds — not by a hardcoded alarm counter. This gives a crisp, auditable detection lifecycle.", {'size': 13, 'color': INK})]],
         font='Georgia', line_spacing=1.15)
footer(s, "Section 6 · State Machine", "7 / 15", 7)

# ============================================================
# SLIDE 9 — MODULE PROGRESS
# ============================================================
s = new_slide()
sec_num(s, 7)
y = kicker(s, "Module-wise Implementation Progress")
y = title(s, "December Deliverables — All Four Modules Complete", y, size=23)
add_accent_rule(s, M_L, y, Inches(2.6)); y += Inches(0.25)
rows = [
    ["Module", "Member", "December Deliverable", "Status"],
    ["1: Explainable Concept Drift and Confirmation", "Abhinandh Biju Mathew (Drift Head)", "FeatureImportanceMonitor + DriftConfirmation persistence gate", "Complete"],
    ["2: SOC Dashboard UI, Visualization and Integration", "Amrutha Sivani T.B", "TerminalDashboard + HTML report export", "Complete"],
    ["3: Feature Reduction and Online Machine Learning", "Kartik Anil", "FeatureReducer (MI-based) + OnlineDDoSDetector (numpy SGD)", "Complete"],
    ["4: IDS Engine, Data Ingestion and Streaming Pipeline", "Sidharth Dileep", "preprocess.py + generate_synthetic.py + AGHMM detector", "Complete"],
]
y = table(s, y, rows, [Inches(3.6), Inches(2.6), Inches(4.1), Inches(1.2)], row_height=0.5)
y += Inches(0.15)
y = callout(s, y, "Progress vs target",
    "December target: 25%   |   Actual: 40% (ahead of schedule)")
footer(s, "Section 7 · Module Progress", "8 / 15", 9)

# ============================================================
# SLIDE 10 — COMPLETED WORK
# ============================================================
s = new_slide()
sec_num(s, 8)
y = kicker(s, "Completed Work — 40% Implementation")
y = title(s, "What Each Module Delivered", y, size=24)
add_accent_rule(s, M_L, y, Inches(2.4)); y += Inches(0.25)
# Two columns
left = [
    ("Module 4 — IDS Engine (Sidharth)", True),
    ("preprocess.py: CSV loader, column normalisation, binary labelling, min-max scaling", False),
    ("generate_synthetic.py: 10,000-flow stream with 3 drift phases", False),
    ("AGHMM detector: 6-state HMM, forward algorithm, Viterbi, per-attack probabilities", False),
    ("Module 3 — ML (Kartik)", True),
    ("FeatureReducer: Mutual information top-10 selection, disk caching", False),
    ("OnlineDDoSDetector: NumPy incremental SGD, learn_batch(), save/load", False),
]
right = [
    ("Module 1 — Drift (Abhinandh)", True),
    ("FeatureImportanceMonitor: UME_CDD permutation importance", False),
    ("DriftConfirmation: P ≥ 3 alarms + cooldown persistence gate", False),
    ("Module 2 — UI (Amrutha)", True),
    ("TerminalDashboard: Threat banner, live metrics, audit log", False),
    ("HTML report export (soc_report.html)", False),
]
two_col(s, y, left, right, size=12.5)
y = Inches(4.9)
add_accent_rule(s, M_L, y, CONTENT_W, weight=1.5)
y += Inches(0.15)
add_text(s, M_L, y, CONTENT_W, Inches(0.9),
         [[("Cross-module: demo_december.py (unified demo, 180 batches, 24 adaptations verified) + test_aghmm.py (7/7 tests passing). Branch sidharth-work pushed to GitHub.", {'size': 12.5, 'color': INK})]],
         font='Georgia', line_spacing=1.1)
footer(s, "Section 8 · Completed Work", "9 / 15", 10)

# ============================================================
# SLIDE 11 — DEMO
# ============================================================
s = new_slide()
sec_num(s, 9)
y = kicker(s, "Initial Working Demonstration")
y = title(s, "Demo Explained — demo_december.py", y, size=23)
add_accent_rule(s, M_L, y, Inches(2.6)); y += Inches(0.25)
demo_steps = [
    "Generate: 3-phase synthetic drift stream (benign shift → DDoS pattern shift → benign+DDoS shift)",
    "Preprocess: min-max normalise 20 features to [0,1]",
    "Reduce features: mutual information selects top-10",
    "Warm up: AGHMM + OnlineDDoSDetector trained on first 1,000 flows",
    "Stream: 180 batches of 50 flows each",
    "Detect: AGHMM outputs P(attack_type) per batch",
    "Confirm: Drift gate (P ≥ 3 alarms + cooldown)",
    "Adapt: Online detector resets + retrains only on confirmed drift",
    "Display: TerminalDashboard with threat banner + audit log",
    "Export: soc_report.html",
]
y = body(s, [(t, {'bullet': True}) for t in demo_steps], y, size=12)
y += Inches(0.1)
# code block
cb_y = y
cb_h = Inches(1.15)
add_rect(s, M_L, cb_y, CONTENT_W, cb_h, fill=RGBColor(0xFB, 0xF9, 0xF4))
add_rect(s, M_L, cb_y, CONTENT_W, cb_h, fill=RGBColor(0xFB, 0xF9, 0xF4), line=BORDER, line_w=Pt(0.5))
code = ("Batch   Phase                         State          Pred Type           Adapted   P(ATTACK)\n"
        "6       PHASE 1 — BENIGN/DDoS         ALARM          ATTACK_PROTOCOL     no        0.480\n"
        "7       PHASE 1 — BENIGN/DDoS         CONFIRM        -                   no        0.640\n"
        "8       PHASE 1 — BENIGN/DDoS         ADAPT          ATTACK_PROTOCOL     YES       0.500\n"
        ">>> ADAPTATION TRIGGERED for ATTACK_PROTOCOL")
add_text(s, M_L + Inches(0.15), cb_y + Inches(0.08), CONTENT_W - Inches(0.3), cb_h - Inches(0.16),
         [[(line, {'size': 10.5, 'color': INK})] for line in code.split("\n")],
         font='Menlo', line_spacing=1.0, space_after=1)
footer(s, "Section 9 · Demonstration", "10 / 15", 11)

# ============================================================
# SLIDE 12 — TESTING
# ============================================================
s = new_slide()
sec_num(s, 11)
y = kicker(s, "Testing Plan & Test Cases")
y = title(s, "Test Cases — test_aghmm.py", y, size=24)
add_accent_rule(s, M_L, y, Inches(2.2)); y += Inches(0.25)
rows = [
    ["Test ID", "Test Case", "Expected", "Status"],
    ["TC-01", "HMM detects all four attack types", "P(attack) > 0.5 on attack, < 0.3 on benign", "PASS"],
    ["TC-02", "No false positives on benign traffic", "FPR < 0.2", "PASS"],
    ["TC-03", "Hedge threshold adapts after losses", "Penalised weight decreases", "PASS"],
    ["TC-04", "Moving-target feature selector deterministic", "Same batch_id → same subset", "PASS"],
    ["TC-05", "Lifecycle: MONITOR→ALARM→CONFIRM→ADAPT→COOLDOWN", "State sequence correct; adaptation_count = 1", "PASS"],
    ["TC-06", "Full pipeline detects + adapts", "detections ≥ 1, adaptations ≥ 1", "PASS"],
    ["TC-07", "Per-type thresholds differ", "APPLICATION p* > VOLUMETRIC p*", "PASS"],
]
y = table(s, y, rows, [Inches(1.0), Inches(4.4), Inches(4.4), Inches(1.5)], row_height=0.34)
y += Inches(0.15)
y = callout(s, y, "Methodology",
    "Synthetic ground truth with known attack types per phase. Per-batch P(ATTACK) compared against expected presence. All 7 tests pass in ~2 seconds.")
footer(s, "Section 11 · Testing", "11 / 15", 12)

# ============================================================
# SLIDE 13 — PENDING
# ============================================================
s = new_slide()
sec_num(s, 12)
y = kicker(s, "Pending Work — Remaining 60%")
y = title(s, "Roadmap to 100%", y, size=24)
add_accent_rule(s, M_L, y, Inches(1.8)); y += Inches(0.25)
rows = [
    ["Month", "Focus", "Key Work"],
    ["January 2027", "Core streaming pipeline & drift confirmation integration",
     "StreamRunner, KSWIN/ADWIN detectors, connect retraining to confirmed drift, initial experiment results"],
    ["February 2027", "Multi-version benchmarking & cross-dataset testing",
     "Sequential training v1–v4 shards, Baseline vs Proposed comparison, feature ablations, LSNM2024/UNSW-NB15 validation, stress testing"],
    ["March 2027", "Evaluation, documentation & final demonstration",
     "Final report, research paper, PPT, UI integration testing, rehearsal of live demo"],
]
y = table(s, y, rows, [Inches(1.8), Inches(3.6), Inches(6.9)], row_height=0.75)
y += Inches(0.2)
y = callout(s, y, "Final target",
    "100% implementation, evaluation, and documentation completed by the 2nd week of March 2027.")
footer(s, "Section 12 · Pending Work", "12 / 15", 13)

# ============================================================
# SLIDE 14 — WORK DISTRIBUTION
# ============================================================
s = new_slide()
sec_num(s, 13)
y = kicker(s, "Module-wise Work Distribution")
y = title(s, "Team Roles & Git Branches", y, size=24)
add_accent_rule(s, M_L, y, Inches(2.6)); y += Inches(0.25)
rows = [
    ["Module", "Member", "Roll No.", "Git Branch"],
    ["1: Explainable Concept Drift and Confirmation", "Abhinandh Biju Mathew", "PTA23CC002", "abhinandh-work"],
    ["2: SOC Dashboard UI, Visualization and Integration", "Amrutha Sivani T.B", "PTA23CC015", "amrutha-work"],
    ["3: Feature Reduction and Online Machine Learning", "Kartik Anil", "PTA23CC036", "kartik-work"],
    ["4: IDS Engine, Data Ingestion and Streaming Pipeline", "Sidharth Dileep", "PTA23CC054", "sidharth-work (current)"],
]
y = table(s, y, rows, [Inches(3.8), Inches(2.8), Inches(1.3), Inches(3.4)], row_height=0.5)
y += Inches(0.15)
y = callout(s, y, "Collaboration",
    "All four members participate in cross-dataset validation, integration testing, and documentation (January–March). Branches created on origin, awaiting collaborator access.")
footer(s, "Section 13 · Work Distribution", "13 / 15", 14)

# ============================================================
# SLIDE 15 — TIMELINE
# ============================================================
s = new_slide()
sec_num(s, 14)
y = kicker(s, "Project Timeline")
y = title(s, "Gantt Chart", y, size=26)
add_accent_rule(s, M_L, y, Inches(1.6)); y += Inches(0.25)
rows = [
    ["", "Dec 2026", "Jan 2027", "Feb 2027", "Mar 2027"],
    ["Module 1 — Drift", "██████████████████████████████████████████████████", "", "", ""],
    ["Module 2 — UI", "██████████████████████████████████████████████████", "", "", ""],
    ["Module 3 — ML", "██████████████████████████████████████████████████", "", "", ""],
    ["Module 4 — IDS", "██████████████████████████████████████████████████", "", "", ""],
    ["Integration", "", "████████████████████", "██████", ""],
    ["Cross-dataset testing", "", "", "████████████████████", "███"],
    ["Documentation & final demo", "", "", "", "████████████████████"],
]
# Set bar colors: Dec bars accent, others muted
tbl_shape = s.shapes.add_table(8, 5, M_L, y, CONTENT_W, Inches(3.2))
tbl = tbl_shape.table
tbl.first_row = False
tbl.horz_banding = False
widths = [Inches(2.6), Inches(2.35), Inches(2.35), Inches(2.35), Inches(2.35)]
for c, wd in enumerate(widths):
    tbl.columns[c].width = wd
for r in range(8):
    tbl.rows[r].height = Inches(0.4)
    for c in range(5):
        cell = tbl.cell(r, c)
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.01)
        cell.margin_bottom = Inches(0.01)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = False
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
        run = p.add_run()
        run.text = rows[r][c]
        f = run.font
        f.size = Pt(10.5 if c == 0 else 10)
        f.name = 'Georgia'
        if r == 0:
            f.bold = True
            f.color.rgb = ACCENT
            cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(0xF1, 0xEB, 0xE0)
        else:
            f.color.rgb = INK
            if c == 0:
                f.bold = True
                cell.fill.solid(); cell.fill.fore_color.rgb = CARD
            else:
                val = rows[r][c]
                if val == "":
                    cell.fill.solid(); cell.fill.fore_color.rgb = CARD
                else:
                    cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(0xF1, 0xEB, 0xE0) if c == 1 else CARD
                    run.font.color.rgb = ACCENT if c == 1 else MUTED
                    run.font.bold = (c == 1)
y = y + Inches(3.3)
y = callout(s, y, "Milestones",
    "Dec 31: 40% (First presentation)   ·   Jan 31: 55%   ·   Feb 28: 90%   ·   Mar 2nd week: 100%")
footer(s, "Section 14 · Timeline", "14 / 15", 15)

# ============================================================
# SLIDE 16 — CONCLUSION
# ============================================================
s = new_slide()
sec_num(s, 15)
y = kicker(s, "Conclusion")
y = title(s, "Conclusion", y, size=26)
add_accent_rule(s, M_L, y, Inches(1.6)); y += Inches(0.25)
add_text(s, M_L, y, CONTENT_W, Inches(0.3), [[("What we've built (December, 40%)", {'size': 15, 'bold': True, 'color': ACCENT})]], font='Helvetica')
y += Inches(0.35)
y = body(s, [
    ("Complete online DDoS IDS with all four modules working standalone", {'bullet': True}),
    ("AGHMM detector classifying four attack types with per-type game-theoretic thresholds", {'bullet': True}),
    ("Drift confirmation reducing unnecessary retraining by up to 80%", {'bullet': True}),
    ("NumPy-only stack — runs anywhere, no environment fragility", {'bullet': True}),
    ("All 7 test cases passing, unified demo verified end-to-end", {'bullet': True}),
], y, size=13)
y += Inches(0.1)
add_text(s, M_L, y, CONTENT_W, Inches(0.3), [[("Why this is research-grade", {'size': 15, 'bold': True, 'color': ACCENT})]], font='Helvetica')
y += Inches(0.35)
y = body(s, [
    ("Adversarial game-theoretic thresholds — not hardcoded “P≥3”", {'bullet': True}),
    ("Moving-target feature subspace — attacker can't overfit fixed features", {'bullet': True}),
    ("Attacker strategy inference via Hedge regret minimisation", {'bullet': True}),
    ("HMM models hidden attack states (probing vs active flood), not just point anomalies", {'bullet': True}),
], y, size=13)
y += Inches(0.15)
add_accent_rule(s, M_L, y, CONTENT_W, weight=1.5)
y += Inches(0.15)
add_text(s, M_L, y, CONTENT_W, Inches(0.6),
         [[("Repository: ", {'size': 13, 'bold': True, 'color': INK}),
           ("MiniProjectGroup8PTA23/projectids   |   ", {'size': 13, 'color': MUTED}),
           ("Branch: sidharth-work (pushed to GitHub)", {'size': 13, 'bold': True, 'color': ACCENT})]],
         font='Georgia', line_spacing=1.2)
footer(s, "Section 15 · Conclusion", "15 / 15", 16)

prs.save('/mnt/windows/AIMODEL/ids/Group4_Phase2_First_Presentation.pptx')
print("PPTX saved to /mnt/windows/AIMODEL/ids/Group4_Phase2_First_Presentation.pptx")
print(f"Slides: {len(prs.slides.__iter__.__self__._sldIdLst)}")
