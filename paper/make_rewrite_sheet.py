#!/usr/bin/env python3
"""Build paper/rewrite_sheet.docx from paper/main.tex: every section and paragraph of the draft (shaded,
for reference), the numbers it contains, and an empty box for the author's own version.

    python3 paper/make_rewrite_sheet.py
"""
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
tex = (HERE / "main.tex").read_text()

APPENDIX = ["app:tags", "app:precision", "app:stability", "app:order", "app:more", "app:thinking", "app:holdout"]
REFS = {k: f"Appendix {chr(65 + i)}" for i, k in enumerate(APPENDIX)}
REFS.update({"tab:main": "Table 1", "fig:rc": "Figure 1", "fig:conf": "Figure 2", "fig:task": "Figure 3"})


def plain(latex: str) -> str:
    latex = re.sub(r"\\cite[pt]?\{([^}]*)\}", lambda m: f"[cite: {m.group(1).replace(',', ', ')}]", latex)
    latex = re.sub(r"(Appendix|Table|Figure)?~?\\ref\{([^}]*)\}", lambda m: REFS.get(m.group(2), m.group(2)), latex)
    latex = re.sub(r"\\label\{[^}]*\}", "", latex)
    latex = re.sub(r"\\[td]?frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2\\,", latex)   # 2/3 c_0
    out = subprocess.run(["pandoc", "-f", "latex", "-t", "plain", "--wrap=none"], input=latex,
                         capture_output=True, text=True, check=True).stdout
    out = re.sub(r"[ \t]+", " ", out.strip())
    return re.sub(r"\n\s*\n", "\n", out)            # keep list items on their own lines


def numbers(text: str) -> list[str]:
    text = re.sub(r"\[cite: [^\]]*\]", "", text)      # not the years in citation keys
    found = re.findall(r"(?<![A-Za-z\d.,])(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:\s?%)?(?![A-Za-z\d])", text)
    seen, out = set(), []
    for n in (x.strip() for x in found):
        if n not in seen and not re.fullmatch(r"\d", n):
            seen.add(n)
            out.append(n)
    return out


def caption_of(env: str) -> str:
    m = re.search(r"\\caption\{", env)
    if not m:
        return ""
    i, depth = m.end(), 1
    while depth:
        depth += {"{": 1, "}": -1}.get(env[i], 0)
        i += 1
    return env[m.end():i - 1]


# ---- split the document into blocks: (kind, title, latex) -------------------------------------------------
body = tex[tex.index("\\maketitle") + len("\\maketitle"):tex.index("\\end{document}")]
title = re.search(r"\\title\{(.*?)\}\n", tex, re.S).group(1).replace("\\\\", " — ")
blocks = [("heading1", "Title", None), ("para", "", title)]
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S).group(1)
blocks += [("heading1", "Abstract", None), ("para", "", abstract)]
body = body[body.index("\\end{abstract}") + len("\\end{abstract}"):]
body = re.sub(r"\\bibliography\{[^}]*\}|\\bibliographystyle\{[^}]*\}", "", body)

in_appendix, counters = False, {"table": 0, "figure": 0}
env_re = re.compile(r"\\begin\{(table|figure|center)\}.*?\\end\{\1\}", re.S)
envs = []                                   # tables and figures can contain blank lines: take them out first


def _stash(m):
    envs.append(m)
    return f"\n\n@@ENV{len(envs) - 1}@@\n\n"


body = env_re.sub(_stash, body)
for chunk in re.split(r"\n\s*\n", body):
    chunk = chunk.strip()
    if not chunk or chunk.startswith("%"):
        continue
    if chunk.startswith("\\appendix"):
        in_appendix = True
        blocks.append(("heading0", "Appendix", None))
        chunk = chunk[len("\\appendix"):].strip()
        if not chunk:
            continue
    m = re.match(r"\\section\{(.*?)\}(\\label\{[^}]*\})?", chunk)
    if m:
        label = re.search(r"\\label\{([^}]*)\}", chunk)
        name = plain(m.group(1))
        if label and label.group(1) in REFS and in_appendix:
            name = f"{REFS[label.group(1)]}: {name}"
        blocks.append(("heading1", name, None))
        chunk = chunk[m.end():].strip()
        if not chunk:
            continue
    for i in map(int, re.findall(r"@@ENV(\d+)@@", chunk)):
        env = envs[i]
        kind = env.group(1)
        cap = caption_of(env.group(0))
        if kind in ("table", "figure"):
            counters[kind] += 1
        what = {"table": f"Table {counters['table']}", "figure": f"Figure {counters['figure']}"}.get(kind, "Table")
        blocks.append(("float", what, cap))
    rest = re.sub(r"@@ENV\d+@@", "", chunk).strip()
    if rest:
        blocks.append(("para", "", rest))

# ---- write the Word file -----------------------------------------------------------------------------------
doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10.5)
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2)
    s.top_margin = s.bottom_margin = Cm(2)


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hex_fill)
    tcPr.append(sh)


def box(label: str, text: str | None, fill: str, lines: int = 0, italic=False, bold_first=False):
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    c = t.rows[0].cells[0]
    shade(c, fill)
    p = c.paragraphs[0]
    r = p.add_run(label)
    r.bold, r.font.size, r.font.color.rgb = True, Pt(8.5), RGBColor(0x55, 0x55, 0x55)
    if text:
        q = c.add_paragraph()
        head, sep, rest = text.partition("\n") if bold_first else ("", "", text)
        if head:
            h = q.add_run(head + " ")
            h.bold, h.font.size = True, Pt(9.5)
        rr = q.add_run(rest)
        rr.italic = italic
        rr.font.size = Pt(9.5)
    for _ in range(lines):
        c.add_paragraph()
    doc.add_paragraph()


doc.add_heading("Paper rewrite sheet", 0)
intro = doc.add_paragraph()
intro.add_run("For each part: read the draft (grey, AI-written, for reference only), close it, and write "
              "the part in your own words in the white box. ").bold = True
doc.add_paragraph("• Keep every number exactly as it is; each part lists its numbers under the draft. If you "
                  "change a claim, check it against the notes/ file first.")
doc.add_paragraph("• Citations are shown as [cite: key]; keep the same keys so they can go back into the LaTeX "
                  "file. Tables and figures stay as they are: only their captions need your words.")
doc.add_paragraph("• The ICLR Tiny Papers track does not allow AI-generated text. For the workshop, add the "
                  "AI-use statement at the end (what AI was used for: code, analysis, drafting help).")
doc.add_paragraph("• Main text limit: 4 pages. If your version is longer, cut, don't shrink the font.")

for kind, name, latex in blocks:
    if kind == "heading0":
        doc.add_page_break()
        doc.add_heading(name, 1)
        continue
    if kind == "heading1":
        doc.add_heading(name, 2)
        continue
    text = plain(latex)
    if kind == "float":
        if not text:
            continue
        para = None
        label = f"{name} caption — draft (AI-written)"
    else:
        para = re.match(r"^(\S[^.]{0,60}?\.)\s", text) if latex.lstrip().startswith("\\paragraph") else None
        label = "Draft (AI-written)"
    nums = numbers(text)
    box(label, text + (f"\n\nNumbers to keep: {', '.join(nums)}" if nums else ""), "EDEDED",
        bold_first=bool(para))
    box("Your version", None, "FFFFFF", lines=max(3, len(text) // 160))

for heading, hint in (("Acknowledgements (camera-ready only; leave out for anonymous review)",
                       "Your supervisor, the doctor who labelled the questions (ask first), your friend who "
                       "ran the H100 job, Kaggle compute."),
                      ("AI-use statement", "Say what AI tools were used for (code, analysis, drafting) and "
                       "that you wrote and checked the final text.")):
    doc.add_heading(heading, 2)
    box("What to cover", hint, "EDEDED", italic=True)
    box("Your version", None, "FFFFFF", lines=5)

out = HERE / "rewrite_sheet.docx"
doc.save(out)
print(f"wrote {out}: {sum(k in ('para', 'float') for k, *_ in blocks)} parts")
