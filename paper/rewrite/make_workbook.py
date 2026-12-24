#!/usr/bin/env python3
"""Build the rewrite workbook (paper/rewrite/rewrite_workbook.docx) from paper/main.tex.

    python3 paper/rewrite/make_workbook.py

Every block of the paper (title, abstract, each paragraph, each figure or table caption, each appendix
paragraph) becomes: the current draft text (AI-written, for reference) and an empty box underneath for
the author's own version. Dark page, light text. References are resolved from paper/main.aux (run
latexmk first); citations are kept as [cite: key] so they can be put back exactly.
"""
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
TEX = HERE.parent / "main.tex"
AUX = HERE.parent / "main.aux"
OUT = HERE / "rewrite_workbook.docx"

BG, BOX, BORDER = "17181C", "23252B", "5B8DEF"
TEXT, MUTED, ACCENT, FAINT = RGBColor(0xE8, 0xE8, 0xEA), RGBColor(0xA9, 0xAD, 0xB6), RGBColor(0x8F, 0xB4, 0xFF), RGBColor(0x7C, 0x80, 0x8A)

# ---- LaTeX -> blocks ---------------------------------------------------------------------------------
tex = TEX.read_text()
labels = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", AUX.read_text())) if AUX.exists() else {}
title = re.search(r"\\title\{(.*?)\}\n", tex, re.S).group(1).replace("?\\\\", "? ").replace("\\\\", ": ")
body = tex[tex.index("\\maketitle") + len("\\maketitle"):tex.index("\\end{document}")]
body = re.sub(r"\\bibliography\{[^}]*\}|\\bibliographystyle\{[^}]*\}", "", body)
body = re.sub(r"(?m)^%.*$", "", body)


def prep(s: str) -> str:
    s = re.sub(r"\\cite[pt]?\{([^}]*)\}", lambda m: "[cite: " + m.group(1).replace(",", ", ") + "]", s)
    s = re.sub(r"(Table|Figure|Appendix|Section)~\\ref\{([^}]+)\}", lambda m: f"{m.group(1)} {labels.get(m.group(2), '?')}", s)
    s = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels.get(m.group(1), "?"), s)
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    # pandoc's plain writer leaves fractions as raw LaTeX: write them inline (2/3 c_0)
    s = re.sub(r"\\t?frac\{(\w+)\}\{(\w+)\}", r"\1/\2\\,", s)
    return s


def plain(s: str) -> str:
    out = subprocess.run(["pandoc", "-f", "latex", "-t", "plain", "--wrap=none"], input=prep(s),
                         capture_output=True, text=True).stdout
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def caption_of(env: str) -> str:
    i = env.find("\\caption{")
    if i < 0:
        return ""
    j, depth = i + len("\\caption{"), 1
    k = j
    while depth:
        depth += {"{": 1, "}": -1}.get(env[k], 0)
        k += 1
    return env[j:k - 1]


blocks = [("title", "Title", plain(title))]
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S)
blocks.append(("block", "Abstract", plain(abstract.group(1))))
body = body[abstract.end():]

appendix = False
for part in re.split(r"(?=\\section\{)|(?=\\appendix)", body):
    part = part.strip()
    if not part:
        continue
    if part.startswith("\\appendix"):
        appendix = True
        blocks.append(("part", "Appendix", ""))
        part = part[len("\\appendix"):].strip()
        if not part:
            continue
    m = re.match(r"\\section\{(.*?)\}", part)
    if m:
        name = plain(m.group(1))
        letter = labels.get(next(iter(re.findall(r"\\label\{([^}]+)\}", part[:200])), ""), "")
        blocks.append(("section", f"{letter + '  ' if appendix and letter else ''}{name}", ""))
        part = part[m.end():]
    # figures and tables: caption to rewrite, contents kept as they are
    def env_sub(mm):
        kind = "Figure" if mm.group(1) == "figure" else "Table"
        blocks_env.append((kind, caption_of(mm.group(0))))
        return f"\n\n@@ENV{len(blocks_env) - 1}@@\n\n"
    blocks_env = []
    part = re.sub(r"\\begin\{(figure|table)\}.*?\\end\{\1\}", env_sub, part, flags=re.S)
    # loose tables in the appendix (center + tabular): no rewrite needed
    part = re.sub(r"\\begin\{center\}.*?\\end\{center\}", "\n\n@@TABLE@@\n\n", part, flags=re.S)
    chunks = [c.strip() for c in re.split(r"\n\s*\n", part) if c.strip()]
    merged = []                                  # a lead-in sentence ending in ":" goes with the list after it
    for c in chunks:
        if merged and merged[-1].rstrip().endswith(":") and c.startswith("\\begin{enumerate}"):
            merged[-1] += "\n\n" + c
        else:
            merged.append(c)
    n_par = 0
    for c in merged:
        e = re.fullmatch(r"@@ENV(\d+)@@", c)
        if e:
            kind, cap = blocks_env[int(e.group(1))]
            blocks.append(("caption", f"{kind} caption", plain(cap)))
            blocks.append(("note", f"The {kind.lower()} itself stays as it is: only the caption is rewritten.", ""))
            continue
        if c == "@@TABLE@@":
            blocks.append(("note", "Table: numbers stay exactly as they are; nothing to rewrite here.", ""))
            continue
        pm = re.match(r"\\paragraph\{(.*?)\}", c)
        if not pm:
            n_par += 1
        label = plain(pm.group(1)).rstrip(".") if pm else f"Paragraph {n_par}"
        text = plain(c)
        if text:
            blocks.append(("block", label, text))

# ---- docx --------------------------------------------------------------------------------------------
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.2))
sec.top_margin = sec.bottom_margin = Cm(2.0)

# dark page: document background + "display background" setting
bg = OxmlElement("w:background")
bg.set(qn("w:color"), BG)
doc.element.insert(0, bg)
disp = OxmlElement("w:displayBackgroundShape")
doc.settings.element.insert(0, disp)

st = doc.styles["Normal"]
st.font.name, st.font.size, st.font.color.rgb = "Calibri", Pt(11), TEXT
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(4)
st.paragraph_format.line_spacing = 1.15
for name, size in (("Title", 22), ("Heading 1", 16), ("Heading 2", 12.5)):
    h = doc.styles[name]
    h.font.name, h.font.size, h.font.color.rgb, h.font.bold = "Calibri", Pt(size), ACCENT, True
    h.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if h.element.rPr.rFonts.get(qn("w:asciiTheme")) else None
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        h.element.rPr.rFonts.attrib.pop(qn(attr), None)
    h.element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    h.element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
# the Title style has a coloured bottom border by default in some templates: drop it
for el in doc.styles["Title"].element.findall(".//" + qn("w:pBdr")):
    el.getparent().remove(el)


def para(text="", color=TEXT, size=11, bold=False, italic=False, after=4, style=None, keep=False):
    p = doc.add_paragraph(style=style)
    p.paragraph_format.keep_with_next = keep
    if text:
        r = p.add_run(text)
        r.font.color.rgb, r.font.size, r.bold, r.italic = color, Pt(size), bold, italic
    p.paragraph_format.space_after = Pt(after)
    return p


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"), sh.set(qn("w:color"), "auto"), sh.set(qn("w:fill"), fill)
    tcPr.append(sh)


def borders(table, color, size=10):
    tblPr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"), e.set(qn("w:sz"), str(size)), e.set(qn("w:color"), color)
        b.append(e)
    tblPr.append(b)


def box(lines=4):
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    borders(t, BORDER, 12)
    c = t.rows[0].cells[0]
    trPr = t.rows[0]._tr.get_or_add_trPr()          # never split a box across pages
    cant = OxmlElement("w:cantSplit")
    trPr.append(cant)
    shade(c, BOX)
    c.paragraphs[0].paragraph_format.space_after = Pt(2)
    for _ in range(lines - 1):
        c.add_paragraph().paragraph_format.space_after = Pt(2)
    for p in c.paragraphs:
        p.paragraph_format.line_spacing = 1.3
    doc.add_paragraph().paragraph_format.space_after = Pt(6)


def words(s):
    return len(s.split())


doc.add_paragraph(style="Title").add_run("Rewrite workbook")
para(title_text := next(t for k, _, t in blocks if k == "title"), MUTED, 12, italic=True, after=10)

doc.add_heading("What is going on", level=1)
para("This paper asks a simple question: when may a small medical AI model (about 4 billion parameters, small "
     "enough to run inside a hospital) answer an exam-style medical question on its own, and when should it pass "
     "the question to a person or a bigger model? The answer comes with a statistical guarantee: among the "
     "questions the small model keeps, it is wrong at most a chosen share of the time (for example 10%), with "
     "95% confidence. The main surprises are that the medical model (MedGemma) is the riskier one, because it is "
     "confidently wrong, that a second small model can rescue it, and that letting a model \"think\" first makes "
     "it more accurate but even more overconfident.", after=6)
para("Every part of the paper is below, in order. For each one you see the current draft in grey, then an empty "
     "box. Read the draft, close it in your head, and write the same content in your own words in the box. The "
     "draft is AI-written: the venue does not accept AI-generated text, so the words in the boxes have to be "
     "yours. Keep every number exactly as it is (they all come from the result files), and keep [cite: …] markers "
     "where you cite a paper. A word count is shown as a guide only; the main text has to fit in 4 pages. "
     "Tables and figures stay as they are, so only their captions need rewriting. When you are done, send the "
     "file back: your text goes into the LaTeX unchanged, and only the numbers are checked against the results.",
     after=6)
para("Remember to add an AI-use statement that follows the venue's and UPES's rules.", FAINT, 10, italic=True, after=10)

for kind, label, text in blocks:
    if kind == "title":
        doc.add_heading("Title", level=2)
        para(text, MUTED, 10.5)
        para("Your title", FAINT, 9, italic=True, after=2, keep=True)
        box(2)
    elif kind == "part":
        doc.add_page_break()
        doc.add_heading("Appendix", level=1)
        para("Appendix sections are read by fewer people; plainer writing is fine here.", FAINT, 10, italic=True, after=8)
    elif kind == "section":
        doc.add_heading(label, level=1)
    elif kind == "note":
        para(label, FAINT, 9.5, italic=True, after=8)
    else:
        doc.add_heading(label, level=2)
        n = words(text)
        para(f"Draft  ·  {n} words", FAINT, 9, italic=True, after=2)
        for line in text.split("\n\n"):
            para(line.replace("\n", " "), MUTED, 10.5, after=3)
        para("Your version", FAINT, 9, italic=True, after=2, keep=True)
        box(max(3, min(12, n // 18 + 2)))

doc.core_properties.title = "Rewrite workbook"
doc.save(OUT)
print(f"wrote {OUT}: {sum(k in ('block', 'caption', 'title') for k, _, _ in blocks)} boxes")
