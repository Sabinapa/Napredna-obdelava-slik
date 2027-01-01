"""Skupna orodja za Word dokumente za zagovor (slogi, tabele, slike, koda, kazalo).

Prevzeto iz semanticna-segmentacija/zagovor/docx_orodja.py, da so dokumenti vseh vaj enaki.
"""
import ast
import base64
import re
import textwrap
from pathlib import Path

import nbformat
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
IMG = HERE / 'slike'

BODY_FONT = 'Arial'
CODE_FONT = 'Consolas'
LEFT = WD_ALIGN_PARAGRAPH.LEFT


def code_of(file, name, start=None, end=None):
    """Izvorna koda funkcije/razreda (`Razred.metoda` za metode) iz datoteke, po želji
    le del med vrstico, ki vsebuje `start`, in vrstico, ki vsebuje `end` (vključno)."""
    text = (ROOT / file).read_text(encoding='utf-8')
    lines = text.splitlines()
    tree = ast.parse(text)
    parts = name.split('.')
    nodes = tree.body
    node = None
    for p in parts:
        node = next(n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == p)
        nodes = node.body
    first = node.lineno - 1
    if getattr(node, 'decorator_list', None):
        first = node.decorator_list[0].lineno - 1
    seg = lines[first:node.end_lineno]
    return _slice(seg, start, end)


def lines_of(file, start, end):
    lines = (ROOT / file).read_text(encoding='utf-8').splitlines()
    return _slice(lines, start, end)


def _slice(seg, start, end):
    if start is not None:
        i0 = next(i for i, l in enumerate(seg) if start in l)
        seg = seg[i0:]
    if end is not None:
        i1 = next(i for i, l in enumerate(seg) if end in l)
        seg = seg[:i1 + 1]
    return textwrap.dedent('\n'.join(seg)).rstrip()


# ======================================================================================
# Pomožne funkcije za Word
# ======================================================================================
def set_run_font(rpr_parent, name):
    """Nastavi pisavo za vse skripte (ascii, hAnsi, eastAsia, cs) in odstrani teme."""
    rpr = rpr_parent.get_or_add_rPr()
    rfonts = rpr.find(qn('w:rFonts'))
    if rfonts is None:
        rfonts = OxmlElement('w:rFonts')
        rpr.insert(0, rfonts)
    for a in ('w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme'):
        if rfonts.get(qn(a)) is not None:
            del rfonts.attrib[qn(a)]
    for a in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
        rfonts.set(qn(a), name)


def style_font(style, name, size, bold=None, italic=None, color=RGBColor(0, 0, 0)):
    style.font.name = name
    style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color is not None:
        style.font.color.rgb = color
    set_run_font(style.element, name)


def shade(element_pr, fill):
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), fill)
    element_pr.append(shd)


def add_field(paragraph, instr, placeholder=''):
    r = paragraph.add_run()
    fc = OxmlElement('w:fldChar'); fc.set(qn('w:fldCharType'), 'begin'); r._r.append(fc)
    r = paragraph.add_run()
    it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = instr; r._r.append(it)
    r = paragraph.add_run()
    fc = OxmlElement('w:fldChar'); fc.set(qn('w:fldCharType'), 'separate'); r._r.append(fc)
    r = paragraph.add_run(placeholder)
    r = paragraph.add_run()
    fc = OxmlElement('w:fldChar'); fc.set(qn('w:fldCharType'), 'end'); r._r.append(fc)


INLINE = re.compile(r'(\*\*.+?\*\*|`[^`]+`|\^\{[^}]*\}|_\{[^}]*\})')


class Doc:
    def __init__(self):
        self.d = Document()
        self.fig_n = 0
        self.tab_n = 0
        self._setup()

    # ---------------------------------------------------------------- slogi in stran
    def _setup(self):
        d = self.d
        sec = d.sections[0]
        sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
        sec.left_margin = sec.right_margin = Cm(2.5)
        sec.top_margin = sec.bottom_margin = Cm(2.0)
        st = d.styles
        normal = st['Normal']
        style_font(normal, BODY_FONT, 12)
        pf = normal.paragraph_format
        pf.line_spacing = 1.15
        pf.space_after = Pt(6)
        pf.space_before = Pt(0)
        # privzeta pisava dokumenta (docDefaults) -> Arial
        rpr_default = d.styles.element.find(qn('w:docDefaults')).find(qn('w:rPrDefault')).find(qn('w:rPr'))
        rf = rpr_default.find(qn('w:rFonts'))
        if rf is not None:
            for a in list(rf.attrib):
                del rf.attrib[a]
            for a in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
                rf.set(qn(a), BODY_FONT)
        for lvl, size in ((1, 16), (2, 14), (3, 12)):
            h = st[f'Heading {lvl}']
            style_font(h, BODY_FONT, size, bold=True, italic=False)
            h.paragraph_format.space_before = Pt(18 if lvl == 1 else 12)
            h.paragraph_format.space_after = Pt(6)
            h.paragraph_format.keep_with_next = True
        for name in ('List Bullet', 'List Number'):
            style_font(st[name], BODY_FONT, 12)
            st[name].paragraph_format.space_after = Pt(3)
            st[name].paragraph_format.line_spacing = 1.15
        cap = st['Caption']
        style_font(cap, BODY_FONT, 11, bold=False, italic=True)
        cap.paragraph_format.space_after = Pt(10)
        for lvl in (1, 2, 3):
            # Strnjeno kazalo, da gre na eno stran.
            toc_style = st.add_style(f'TOC {lvl}', WD_STYLE_TYPE.PARAGRAPH, builtin=True)
            toc_style.base_style = normal
            style_font(toc_style, BODY_FONT, 12)
            toc_style.paragraph_format.left_indent = Cm(0.4 * (lvl - 1))
            toc_style.paragraph_format.line_spacing = 1.0
            toc_style.paragraph_format.space_after = Pt(2)
        # Word naj ob odprtju ponudi posodobitev polj (kazalo, številke strani).
        settings = d.settings.element
        uf = OxmlElement('w:updateFields'); uf.set(qn('w:val'), 'true')
        settings.append(uf)

    # ---------------------------------------------------------------- besedilo
    def _inline(self, p, text, size=None, bold=False):
        for part in INLINE.split(text):
            if not part:
                continue
            if part.startswith('**') and part.endswith('**'):
                r = p.add_run(part[2:-2]); r.bold = True
                set_run_font(r._r, BODY_FONT)
            elif part.startswith('`') and part.endswith('`'):
                r = p.add_run(part[1:-1])
                r.font.name = CODE_FONT
                set_run_font(r._r, CODE_FONT)
                r.font.size = Pt(11 if size is None else size - 1)
                continue
            elif part.startswith('^{'):
                r = p.add_run(part[2:-1]); r.font.superscript = True
                set_run_font(r._r, BODY_FONT)
            elif part.startswith('_{'):
                r = p.add_run(part[2:-1]); r.font.subscript = True
                set_run_font(r._r, BODY_FONT)
            else:
                r = p.add_run(part)
                set_run_font(r._r, BODY_FONT)
                if bold:
                    r.bold = True
            if size:
                r.font.size = Pt(size)
        return p

    def p(self, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        par = self.d.add_paragraph()
        par.alignment = align
        return self._inline(par, text)

    def bullets(self, items, style='List Bullet'):
        for it in items:
            par = self.d.add_paragraph(style=style)
            par.alignment = WD_ALIGN_PARAGRAPH.LEFT
            self._inline(par, it)

    def numbered(self, items):
        # ročno oštevilčeno (ne zanašamo se na številčenje seznamov v predlogi)
        for i, it in enumerate(items, 1):
            par = self.d.add_paragraph()
            par.paragraph_format.left_indent = Cm(0.9)
            par.paragraph_format.first_line_indent = Cm(-0.6)
            par.paragraph_format.space_after = Pt(3)
            self._inline(par, f'{i}. ' + it)

    def eq(self, text):
        par = self.d.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_before = Pt(4)
        par.paragraph_format.space_after = Pt(8)
        return self._inline(par, text)

    def h(self, text, level):
        return self.d.add_heading(text, level)

    def page_break(self):
        self.d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def note(self, text):
        """Poudarjen okvirček (siva podlaga) za ključne misli."""
        par = self.d.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.LEFT
        ppr = par._p.get_or_add_pPr()
        shade(ppr, 'EDEDED')
        par.paragraph_format.left_indent = Cm(0.3)
        par.paragraph_format.right_indent = Cm(0.3)
        par.paragraph_format.keep_together = True
        self._inline(par, text)

    def code(self, src):
        par = self.d.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf = par.paragraph_format
        pf.line_spacing = 1.0
        pf.space_before = Pt(4)
        pf.space_after = Pt(8)
        pf.left_indent = Cm(0.2)
        pf.keep_together = True
        ppr = par._p.get_or_add_pPr()
        shade(ppr, 'F2F2F2')
        lines = src.split('\n')
        for i, line in enumerate(lines):
            r = par.add_run(line)
            r.font.name = CODE_FONT
            set_run_font(r._r, CODE_FONT)
            r.font.size = Pt(8.5)
            if i < len(lines) - 1:
                r.add_break()
        return par

    # ---------------------------------------------------------------- slike, tabele
    def fig(self, path, caption, width_cm=16.0):
        self.fig_n += 1
        par = self.d.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.keep_with_next = True
        par.paragraph_format.space_after = Pt(2)
        par.add_run().add_picture(str(path), width=Cm(width_cm))
        cap = self.d.add_paragraph(style='Caption')
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._inline(cap, f'Slika {self.fig_n}: {caption}')
        return self.fig_n

    def table(self, header, rows, caption, widths=None, size=11, bold_last=False):
        self.tab_n += 1
        cap = self.d.add_paragraph(style='Caption')
        cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cap.paragraph_format.keep_with_next = True
        cap.paragraph_format.space_after = Pt(3)
        self._inline(cap, f'Tabela {self.tab_n}: {caption}')
        t = self.d.add_table(rows=1 + len(rows), cols=len(header))
        t.style = self.d.styles['Table Grid']
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, htxt in enumerate(header):
            cell = t.rows[0].cells[j]
            cell.paragraphs[0].paragraph_format.space_after = Pt(0)
            self._inline(cell.paragraphs[0], htxt, size=size, bold=True)
            shade(cell._tc.get_or_add_tcPr(), 'D9D9D9')
        # glava se ponovi na novi strani
        trpr = t.rows[0]._tr.get_or_add_trPr()
        th = OxmlElement('w:tblHeader'); th.set(qn('w:val'), 'true'); trpr.append(th)
        for i, row in enumerate(rows, 1):
            for j, txt in enumerate(row):
                cell = t.rows[i].cells[j]
                par = cell.paragraphs[0]
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.line_spacing = 1.0
                self._inline(par, str(txt), size=size, bold=(bold_last and i == len(rows)))
        if widths:
            for row in t.rows:
                for j, w in enumerate(widths):
                    row.cells[j].width = Cm(w)
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)
        return t

    def save(self, path):
        self.d.save(str(path))


def footer_page_numbers(D):
    sec = D.d.sections[0]
    sec.different_first_page_header_footer = True
    par = sec.footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(par, 'PAGE', '1')
    for r in par.runs:
        set_run_font(r._r, BODY_FONT)
        r.font.size = Pt(11)


def fill_toc_with_word(path):
    """Če je na voljo Microsoft Word (Windows), z njim izpolni kazalo vsebine, nato pa
    slogom ponovno nastavi pisavo Arial (Word ob shranjevanju pisavo premakne v privzete
    nastavitve dokumenta) in odstrani zahtevo za posodobitev polj ob odprtju."""
    import subprocess
    ps = ("$w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0; "
          f"try {{ $d = $w.Documents.Open('{path}', $false, $false); "
          "$d.TablesOfContents | ForEach-Object { $_.Update() }; $d.Save(); "
          "'strani: ' + $d.ComputeStatistics(2); $d.Close(0) } finally { $w.Quit() }")
    try:
        res = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        print('Word ni na voljo: kazalo posodobite ročno (desni klik -> Posodobi polje).')
        return
    if res.returncode != 0 or 'strani' not in res.stdout:
        print('Word ni na voljo: kazalo posodobite ročno (desni klik -> Posodobi polje).')
        return
    print('Word:', res.stdout.strip())
    d = Document(str(path))
    st = d.styles
    style_font(st['Normal'], BODY_FONT, 12)
    st['Normal'].paragraph_format.line_spacing = 1.15
    for lvl, size in ((1, 16), (2, 14), (3, 12)):
        style_font(st[f'Heading {lvl}'], BODY_FONT, size, bold=True, italic=False)
    for name in ('List Bullet', 'List Number'):
        style_font(st[name], BODY_FONT, 12)
    style_font(st['Caption'], BODY_FONT, 11, bold=False, italic=True)
    s = d.settings.element
    for uf in s.findall(qn('w:updateFields')):
        s.remove(uf)
    d.save(str(path))
    print('Kazalo izpolnjeno, pisave slogov ponovno nastavljene.')


# ======================================================================================
# Skupni deli vseh treh dokumentov
# ======================================================================================
def extract_notebook_images():
    """Slike iz porocilo.ipynb shrani v zagovor/slike/ z imenom <id celice>_<št. slike>.jpg."""
    IMG.mkdir(parents=True, exist_ok=True)
    nb = nbformat.read(str(ROOT / 'porocilo.ipynb'), as_version=4)
    names = []
    for i, c in enumerate(nb.cells):
        k = 0
        for o in c.get('outputs', []):
            if 'image/jpeg' in o.get('data', {}):
                p = IMG / f'nb_{i:02d}_{k}.jpg'
                p.write_bytes(base64.b64decode(o.data['image/jpeg']))
                names.append(p.name)
                k += 1
    return names


def title_page(D, subtitle, note=None):
    def line(text, size, bold=False, before=0, after=6):
        par = D.d.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_before = Pt(before)
        par.paragraph_format.space_after = Pt(after)
        r = par.add_run(text); r.bold = bold; r.font.size = Pt(size)
        set_run_font(r._r, BODY_FONT)
    line('Napredna uporaba slik', 18, True, 120, 24)
    line('Vaja 3: Doslikava slik z delno konvolucijo', 20, True, 0, 18)
    line(subtitle, 16, after=8)
    line(note or '', 12, after=200)
    line('Sabina Paurič', 14, True)
    D.page_break()


def toc(D, levels='1-2'):
    par = D.d.add_paragraph()
    r = par.add_run('Kazalo'); r.bold = True; r.font.size = Pt(16)
    set_run_font(r._r, BODY_FONT)
    add_field(D.d.add_paragraph(), f'TOC \\o "{levels}" \\h \\z \\u',
              'Desni klik → Posodobi polje → Posodobi celotno tabelo.')


def qa(D, pairs):
    for i, (q, a) in enumerate(pairs, 1):
        par = D.d.add_paragraph()
        par.paragraph_format.keep_with_next = True
        par.paragraph_format.space_after = Pt(2)
        D._inline(par, f'**{i}. {q}**')
        D.p(a, LEFT)


def new_doc():
    D = Doc()
    # Vsak korak (glavno poglavje) se začne na novi strani.
    D.d.styles['Heading 1'].paragraph_format.page_break_before = True
    return D


def finish(D, out):
    # Vrstice tabel vežemo skupaj, da se tabela ne razlomi čez dve strani.
    for t in D.d.tables:
        for row in t.rows[:-1]:
            for cell in row.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.keep_with_next = True
    footer_page_numbers(D)
    D.save(out)
    print('Shranjeno:', out, '| slik:', D.fig_n, '| tabel:', D.tab_n)
    fill_toc_with_word(out)
