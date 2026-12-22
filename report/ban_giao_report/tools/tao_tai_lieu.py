"""Ghép noi_dung_1.md + noi_dung_2.md + bang.json + hinh/ thành TAI_LIEU_BAN_GIAO.md và .docx.

    python report/ban_giao_report/tools/tao_tai_lieu.py     (chạy sau tao_so_lieu_va_hinh.py)
"""
import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
OUT = HERE.parent
T = json.load(open(HERE / "bang.json", encoding="utf-8"))
tltk = (HERE / "tai_lieu_tham_khao.txt").read_text(encoding="utf-8").strip().splitlines()
src = (HERE / "noi_dung_1.md").read_text(encoding="utf-8") + "\n" + (HERE / "noi_dung_2.md").read_text(encoding="utf-8")
src = src.replace("{{tltk}}", "\n".join(f"{i}. {x}" for i, x in enumerate(tltk, 1)))
nb = nh = 0
used_t, used_h = set(), set()


def bang(m):
    global nb
    nb += 1; k = m[1]; t = T[k]; used_t.add(k)
    rows = ["| " + " | ".join(str(c) for c in r) + " |" for r in [t["cot"], ["---"] * len(t["cot"]), *t["dong"]]]
    return f"**Bảng {nb}.** {t['tieu_de']}.\n\n" + "\n".join(rows) + f"\n\nNguồn: `{t['nguon']}`. Sheet Excel: `{k[:31]}`."


def hinh(m):
    global nh
    nh += 1; used_h.add(m[1]); assert (OUT / "hinh" / f"{m[1]}.png").exists(), m[1]
    return f"![Hình {nh}. {m[2]}. File `{m[1]}.png`](hinh/{m[1]}.png)"


md = re.sub(r"\{\{bang:(\w+)\}\}", bang, src)
md = re.sub(r"\{\{hinh:(\w+)\|(.+?)\}\}", hinh, md)
assert "{{" not in md.replace("\\boxed{}", ""), re.findall(r"\{\{.*", md)[:3]
print("bảng chưa dùng:", set(T) - used_t, "| hình chưa dùng:", {p.stem for p in (OUT / "hinh").glob("*.png")} - used_h)
(OUT / "TAI_LIEU_BAN_GIAO.md").write_text(md, encoding="utf-8")

# ------------------------------------------------------------------ docx
d = Document()
s = d.sections[0]; s.page_width, s.page_height = Cm(21), Cm(29.7)
s.left_margin = s.right_margin = Cm(2); s.top_margin = s.bottom_margin = Cm(2)
WIDTH = 17.0
def font(st, name, size, bold=None, color=None):
    st.font.name = name; st.font.size = Pt(size); st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), name)
    for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        st.element.rPr.rFonts.attrib.pop(qn(f"w:{a}"), None)
    if bold is not None: st.font.bold = bold
    if color: st.font.color.rgb = RGBColor.from_string(color)
font(d.styles["Normal"], "Calibri", 11); d.styles["Normal"].paragraph_format.space_after = Pt(6)
for lv, sz, bf in ((1, 18, 18), (2, 14, 14), (3, 12, 10), (4, 11, 8)):
    st = d.styles[f"Heading {lv}"]; font(st, "Calibri", sz, True, "1F3F6E"); st.font.italic = False
    st.paragraph_format.space_before = Pt(bf); st.paragraph_format.space_after = Pt(4); st.paragraph_format.keep_with_next = True
font(d.styles["Title"], "Calibri", 24, True, "1F3F6E")
TOK = re.compile(r"(\*\*.+?\*\*|`[^`]+`|(?<![\w*])\*[^*\s][^*]*?\*(?![\w*])|\^[−\-]?\d+)")


def runs(p, text, size=None, bold=None):
    for part in TOK.split(text):
        if not part: continue
        kw = {}
        if part.startswith("**"): r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`"): r = p.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt((size or 11) - 1); size_set = True
        elif part.startswith("^"): r = p.add_run(part[1:]); r.font.superscript = True
        elif part.startswith("*"): r = p.add_run(part[1:-1]); r.italic = True
        else: r = p.add_run(part)
        if size and not part.startswith("`"): r.font.size = Pt(size)
        if bold: r.bold = True


def shade(el, fill):
    x = OxmlElement("w:shd"); x.set(qn("w:val"), "clear"); x.set(qn("w:color"), "auto"); x.set(qn("w:fill"), fill); el.append(x)


def add_table(rows):
    n = len(rows[0]); size = 9.5 if n <= 5 else 8.5 if n <= 7 else 7.5
    plain = [[re.sub(r"[*`]", "", c) for c in r] for r in rows]
    # độ rộng theo từ dài nhất (tối thiểu) và tổng chữ (co giãn)
    lo = [max(max((len(w) for w in r[j].split()), default=1) for r in plain) * size * .021 + .3 for j in range(n)]
    want = [min(60, max(len(r[j]) for r in plain)) ** .8 for j in range(n)]
    spare = max(0, WIDTH - sum(lo)); w = [a + spare * b / sum(want) for a, b in zip(lo, want)]; k = WIDTH / sum(w); w = [x * k for x in w]
    t = d.add_table(len(rows), n); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    num = [all(re.fullmatch(r"[\s\d.,%–−+\-±/()\[\];×^*]*", r[j]) for r in plain[1:]) for j in range(n)]
    for i, r in enumerate(rows):
        tr = t.rows[i]; pr = tr._tr.get_or_add_trPr(); x = OxmlElement("w:cantSplit"); pr.append(x)
        if i == 0: pr.append(OxmlElement("w:tblHeader"))
        for j, c in enumerate(r):
            cell = tr.cells[j]; cell.width = Cm(w[j]); p = cell.paragraphs[0]; p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1)
            if num[j] and j: p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.keep_with_next = i == 0 or (len(rows) <= 15 and i < len(rows) - 1)
            runs(p, c, size, bold=(i == 0) or None)
            if i == 0: shade(cell._tc.get_or_add_tcPr(), "DDE8F7")
    for j, g in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))): g.set(qn("w:w"), str(int(w[j] * 567)))
    d.add_paragraph().paragraph_format.space_after = Pt(2)


def field(p, code):
    for typ, txt in (("begin", None), (None, code), ("separate", None), ("t", "Nhấn chuột phải, chọn Update Field để hiện mục lục"), ("end", None)):
        r = p.add_run()
        if typ in ("begin", "separate", "end"):
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), typ); r._r.append(e)
        elif typ == "t": r.text = txt
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)


L = md.split("\n"); i = 0
while i < len(L):
    l = L[i]
    if not l.strip(): i += 1; continue
    if l.startswith("```"):
        j = i + 1
        while not L[j].startswith("```"): j += 1
        for k, c in enumerate(L[i + 1:j]):
            p = d.add_paragraph(); p.paragraph_format.space_after = Pt(6 if k == j - i - 2 or l == "```latex" else 0); p.paragraph_format.left_indent = Cm(.4)
            r = p.add_run(c); r.font.name = "Consolas"; r.font.size = Pt(8.5); shade(p._p.get_or_add_pPr(), "F3F3F3")
        i = j + 1; continue
    if l.startswith("|"):
        j = i
        while j < len(L) and L[j].startswith("|"): j += 1
        rows = [[c.strip() for c in x.strip()[1:-1].split("|")] for x in L[i:j]]; assert len({len(r) for r in rows}) == 1, rows[0]
        add_table([rows[0]] + rows[2:]); i = j; continue
    if m := re.match(r"(#+) (.*)", l):
        lv = len(m[1])
        if lv == 1:
            d.add_paragraph(m[2], style="Title")
        else:
            if lv == 2 and m[2].startswith("A."):
                d.add_paragraph("Mục lục").runs[0].bold = True; field(d.add_paragraph(), 'TOC \\o "1-3" \\h \\z \\u')
                d.add_page_break()
            d.add_heading(m[2], lv - 1)
    elif m := re.match(r"!\[(.*)\]\((.*)\)", l):
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True; p.add_run().add_picture(str(OUT / m[2]), width=Cm(14.5))
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; a, b = m[1].split(". ", 1); runs(p, f"**{a}.** {b}", 10)
    elif m := re.match(r"(\d+)\. (.*)", l):
        p = d.add_paragraph(); p.paragraph_format.left_indent = Cm(.9); p.paragraph_format.first_line_indent = Cm(-.7); p.paragraph_format.space_after = Pt(3); runs(p, f"{m[1]}. {m[2]}")
    elif l.startswith("- "):
        p = d.add_paragraph(style="List Bullet"); p.paragraph_format.space_after = Pt(3); runs(p, l[2:])
    elif l.startswith("> "):
        p = d.add_paragraph(); shade(p._p.get_or_add_pPr(), "FFF4E5"); p.paragraph_format.left_indent = Cm(.4); runs(p, l[2:])
    else:
        p = d.add_paragraph(); runs(p, l)
        if re.match(r"\*\*Bảng \d+", l): p.paragraph_format.keep_with_next = True
    i += 1
p = s.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER; field(p, "PAGE"); p.runs[3].text = "1"
d.core_properties.title = "Tài liệu bàn giao để viết report đồ án"; d.core_properties.author = ""
d.save(OUT / "TAI_LIEU_BAN_GIAO.docx")
print("bảng", nb, "hình", nh)
