"""Generator Word dokumenta za pripravo na zagovor (Vaja 1: Odstranjevanje šuma).

Zagon (iz mape Odstranjevanje-suma ali od koderkoli):
    python zagovor/make_docx.py

Potrebuje: python-docx, nbformat, numpy, matplotlib, Pillow.
Slike iz zvezka porocilo.ipynb izvozi v zagovor/slike/ (nb_XX.jpg), nariše še
shemo arhitekture in graf stopnje učenja, nato zgradi Zagovor_Odstranjevanje_suma.docx.
Kodo v dokumentu prebere neposredno iz .py datotek (nič ni prepisano ročno).
"""
import ast
import base64
import math
import re
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import nbformat
import numpy as np
from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
IMG = HERE / 'slike'
OUT = HERE / 'Zagovor_Odstranjevanje_suma.docx'

BODY_FONT = 'Arial'
CODE_FONT = 'Consolas'


# ======================================================================================
# Priprava slik
# ======================================================================================
def extract_notebook_images():
    IMG.mkdir(parents=True, exist_ok=True)
    nb = nbformat.read(ROOT / 'porocilo.ipynb', as_version=4)
    idx = 0
    for c in nb.cells:
        if c.cell_type != 'code':
            continue
        for o in c.get('outputs', []):
            if o.output_type in ('execute_result', 'display_data') and 'image/jpeg' in o.data:
                p = IMG / f'nb_{idx:02d}.jpg'
                if not p.exists():
                    p.write_bytes(base64.b64decode(o.data['image/jpeg']))
                idx += 1
    # Primeri filtriranja imajo 4 vrstice; za dokument vzamemo prvi dve.
    for src, dst in (('nb_12.jpg', 'primeri_add.jpg'), ('nb_13.jpg', 'primeri_mul.jpg')):
        im = Image.open(IMG / src)
        w, h = im.size
        im.crop((0, 0, w, int(round(h / 2)))).save(IMG / dst, quality=92)


def draw_architecture():
    fig, ax = plt.subplots(figsize=(11, 9.2))
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 100)
    ax.axis('off')

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4', fc=fc, ec='black', lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=9.5, family='DejaVu Sans')

    def arrow(x0, y0, x1, y1, label=None):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', lw=1.2))
        if label:
            ax.text((x0 + x1) / 2 + 1, (y0 + y1) / 2, label, fontsize=8.5, color='#333333', va='center')

    c_in, c_b1, c_b2, c_m = '#f2f2f2', '#dbe8f5', '#f7e3cf', '#e3f0dc'
    box(35, 91, 40, 6, 'vhod x (zašumljena slika)\nB × 3 × H × W', c_in)
    arrow(45, 91, 22, 88.3)
    arrow(65, 91, 88, 88.3)
    # prva veja
    ax.text(22, 86.2, 'PRVA VEJA (filtriranje)', fontsize=10, weight='bold', ha='center')
    box(4, 74, 36, 7, 'reshape: vsak barvni kanal je\nsvoja „slika“  →  (3B) × 1 × H × W', c_b1)
    arrow(22, 74, 22, 68)
    box(4, 55, 36, 12, 'Conv2d(1 → 8, 11×11)\npadding = 5, padding_mode = reflect\nbrez bias, linearna aktivacija\n968 parametrov', c_b1)
    arrow(22, 55, 22, 49)
    box(4, 41, 36, 7, 'reshape  →  B × 3 × 8 × H × W\n(8 filtriranih različic vsakega kanala)', c_b1)
    # druga veja
    ax.text(88, 86.2, 'DRUGA VEJA (uteži filtrov)', fontsize=10, weight='bold', ha='center')
    box(70, 76, 36, 6, 'ResNetBlock 3 → 32 (skip: conv 1×1)\n10 400 parametrov', c_b2)
    arrow(88, 76, 88, 72)
    box(70, 66, 36, 5, 'ResNetBlock 32 → 32  (18 624 par.)', c_b2)
    arrow(88, 66, 88, 62)
    box(70, 56, 36, 5, 'ResNetBlock 32 → 32  (18 624 par.)', c_b2)
    arrow(88, 56, 88, 52)
    box(70, 45.5, 36, 6, 'Conv2d 1×1: 32 → 8 razredov\n264 parametrov', c_b2)
    arrow(88, 45.5, 88, 41.5)
    box(70, 35, 36, 6, 'Softmax(dim = 1)\nB × 8 × H × W, vsota po 8 = 1', c_b2)
    # ResNet blok podrobno
    box(44, 58, 22, 22, 'ResNet blok:\nConv 3×3\nBatchNorm\nReLU\nConv 3×3\nBatchNorm\n+ skip(x)\nReLU', '#fbf3ea')
    ax.annotate('', xy=(66.2, 68.5), xytext=(69.6, 68.5), arrowprops=dict(arrowstyle='-', lw=0.8, ls='--'))
    # združitev
    arrow(22, 41, 45, 26)
    arrow(88, 35, 65, 26)
    ax.text(84, 29.5, 'unsqueeze(1)\nB × 1 × 8 × H × W', fontsize=8.5, color='#333333', va='center')
    box(30, 14, 50, 11, 'ZDRUŽITEV:  filtered · weights  (broadcast)\nB × 3 × 8 × H × W\n.sum(dim = 2)  →  B × 3 × H × W', c_m)
    arrow(55, 14, 55, 8)
    box(35, 1.5, 40, 6, 'izhod ŷ (filtrirana RGB slika)\nB × 3 × H × W', c_in)
    ax.text(83, 18, 'Za vsak kanal c in piksel p:\nŷ_c(p) = Σ_k w_k(p) · (f_k * x_c)(p)', fontsize=9.5,
            bbox=dict(fc='white', ec='#888888'))
    fig.tight_layout()
    fig.savefig(IMG / 'arhitektura.png', dpi=170)
    plt.close(fig)


def draw_lr_schedule():
    steps = np.arange(6250)
    lr0, lrmin = 1e-3, 5e-5
    lr = lrmin + 0.5 * (lr0 - lrmin) * (1 + np.cos(np.pi * steps / 6250))
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.plot(steps, lr * 1e3, color='#1f4e79')
    ax.set_xlabel('korak učenja (1 korak = 16 slik)')
    ax.set_ylabel('stopnja učenja [·10⁻³]')
    ax.set_title('CosineAnnealingLR: T_max = 6250, η_max = 1e-3, η_min = 5e-5')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMG / 'lr_cosine.png', dpi=160)
    plt.close(fig)


# ======================================================================================
# Branje kode iz .py datotek
# ======================================================================================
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
        for m in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'):
            setattr(sec, m, Cm(2.5))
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
            try:
                style_font(st[f'TOC {lvl}'], BODY_FONT, 12)
            except KeyError:
                pass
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
            r.font.size = Pt(9)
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


# ======================================================================================
# Vsebina
# ======================================================================================
def title_page(D):
    d = D.d

    def line(text, size, bold=False, space_before=0, space_after=6):
        par = d.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_before = Pt(space_before)
        par.paragraph_format.space_after = Pt(space_after)
        r = par.add_run(text)
        r.bold = bold
        r.font.size = Pt(size)
        set_run_font(r._r, BODY_FONT)

    line('Univerza v Mariboru', 14, space_before=30)
    line('Fakulteta za elektrotehniko, računalništvo in informatiko', 13, space_after=90)
    line('Napredna uporaba slik', 18, bold=True, space_after=24)
    line('Vaja 1: Odstranjevanje šuma z nevronsko mrežo', 20, bold=True, space_after=18)
    line('Gradivo za zagovor', 16, space_after=150)
    line('Sabina Paurič', 14, bold=True, space_after=150)
    line('Maribor, november 2026', 12)
    D.page_break()


def toc(D):
    par = D.d.add_paragraph()
    r = par.add_run('Kazalo vsebine')
    r.bold = True
    r.font.size = Pt(16)
    set_run_font(r._r, BODY_FONT)
    par = D.d.add_paragraph()
    add_field(par, 'TOC \\o "1-3" \\h \\z \\u',
              'Kazalo še ni posodobljeno: desni klik → Posodobi polje → Posodobi celotno tabelo.')
    D.p('Opomba: če kazalo ali številke strani niso prikazani pravilno, kliknite v kazalo z desno tipko '
        '→ **Posodobi polje** → **Posodobi celotno tabelo** (ali pritisnite F9).', WD_ALIGN_PARAGRAPH.LEFT)
    D.page_break()


def sec_uvod(D):
    D.h('1 Uvod in cilj naloge', 1)
    D.p('Cilj vaje je izdelati in naučiti konvolucijsko nevronsko mrežo, ki iz barvne slike odstrani šum, '
        'pri tem pa **ohrani ostre robove**. Arhitektura mreže se zgleduje po klasičnih metodah '
        '**glajenja z ohranjanjem robov** (angl. *edge-preserving smoothing*), katerih skupna ideja je „ne povprečiti '
        'čez rob“. Navodila predlagajo usmerjeno filtriranje: piksel, ki leži ob robu, zgladimo s filtrom, ki je poravnan '
        'vzporedno z robom, piksel na gladki površini pa z okroglim filtrom. Ker za učenje potrebujemo pare „zašumljena – čista '
        'slika“, učne slike generiramo umetno.'.replace('*edge-preserving smoothing*', 'edge-preserving smoothing'))

    D.h('1.1 Kaj zahtevajo navodila', 2)
    D.p('Navodila profesorja zahtevajo naslednje dele:')
    D.bullets([
        '**Generiranje učnih slik:** slika 256 × 256 z naključno barvo ozadja; nanjo rišemo trikotnike, '
        'štirikotnike (3 ali 4 naključne točke, `fillPoly`), elipse (naključno središče, kot in dva polmera, '
        '`ellipse`) in zvezde (središče in 4 ali 5 krakov, vsak krak je črta `line`); vsak lik v drugi naključni '
        'barvi, risanje z anti-aliasingom. Za učenje **5 primerkov vsake vrste lika** v vsaki sliki.',
        '**Šum:** aditivni Gaussov šum N(0, σ) in multiplikativni (pegast) šum N(1, σ), kjer se σ za vsako sliko '
        'naključno izbere iz [0,1; 0,3]. Pred vhodom v mrežo morajo biti vrednosti „smiselne“ (to rešimo z omejitvijo na [0, 1]).',
        '**Mreža z dvema vejama.** Prva veja: sliko razreže na kanale R, G, B, vsak kanal ločeno filtrira z 8 '
        'konvolucijskimi filtri 11 × 11 z linearno prenosno funkcijo, velikost slike se ne sme spremeniti. '
        'Druga veja: trije ResNet bloki (32 kanalov, 3 × 3, BatchNorm ali Dropout, ReLU, residual povezava), '
        'dodatna konvolucija 32 → 8 razredov in softmax. Združitev: izhode prve veje za vsak kanal pomnožimo z '
        'izhodom druge veje, seštejemo preko 8 kanalov in tri dobljene kanale konkateniramo v RGB sliko.',
        '**Učenje:** funkcija izgube MSE, RMSE ali MAE; optimizator Adam/AdamW (lr ≈ 1e-3); dobri rezultati po '
        'približno 100 000 vzorcih (1000 korakov je primernih za preizkušanje).',
        '**Ovrednotenje:** metriki SNR in PSNR na 1000 generiranih slikah; kvalitativna ocena na nekaj realnih '
        'fotografijah (izpostaviti ohranjene in odstranjene podrobnosti); prikaz naučenih filtrov ločeno za '
        'aditivni in multiplikativni šum.',
        '**Oddaja:** `naloga.zip` s `porocilo.ipynb`, njegovim HTML izvozom in lastnimi .py datotekami; '
        'sledi ustni zagovor, kjer se preverja razumevanje (nezadostno razumevanje = 0 točk).',
    ])

    D.h('1.2 Kaj je bilo oddano', 2)
    D.table(['Datoteka', 'Vsebina'], [
        ['`porocilo.ipynb`', 'poročilo v Jupyter zvezku: razlaga, koda, grafi, rezultati, ugotovitve'],
        ['`porocilo.html`', 'HTML izvoz izvedenega zvezka (nbconvert)'],
        ['`generate_image.py`', 'generiranje umetnih učnih slik z liki'],
        ['`generate_noise.py`', 'aditivni in multiplikativni šum'],
        ['`neural_network.py`', 'mreža EPSFilterNet, ResNet blok, učenje, evalvacija, SNR/PSNR, shranjevanje'],
        ['`train.py`', 'skripta za dolgotrajno učenje (poskusi in končna modela)'],
    ], 'Vsebina oddane datoteke naloga.zip.', widths=[4.5, 11.5])
    D.p('Poleg tega so v projektu (a niso del oddaje, ker navodila prepovedujejo druge datoteke) še: naučena '
        'modela `models/model_noise_add.pt` in `models/model_noise_mul.pt`, rezultati poskusov '
        '`models/experiments.json`, izpisi učenja v `logs/`, testne fotografije v `slike/` in avtomatski testi v '
        '`tests/test_all.py`. Zvezek je napisan tako, da modele naloži, če obstajajo, sicer pa učenje izvede sam.')

    D.h('1.3 Povzetek ključnih rezultatov', 2)
    D.bullets([
        'Mreža ima **48 880 parametrov** (prva veja 968, druga veja 47 912).',
        'Končna modela: Adam, lr = 1e-3 s kosinusnim zmanjševanjem, MSE, BatchNorm, **100 000 vzorcev** '
        '(6250 korakov po 16 slik), približno 19 min učenja na model (GPU RTX 5070).',
        'Na 1000 testnih slikah: **aditivni šum** PSNR 15,47 → **30,07 dB** (+14,59 dB), '
        '**multiplikativni šum** PSNR 20,30 → **34,79 dB** (+14,49 dB). Mreža izboljša 100 % slik.',
        'Mreža je za **približno 6 dB** boljša od najboljšega klasičnega filtra: za 5,6 dB od mediane (aditivni šum) in '
        'za 6,6 dB od bilateralnega filtra (multiplikativni šum).',
        'Naučeni filtri so večinoma **enostranski** (povprečijo le z ene strani središča); druga veja jih ob '
        'robu izbere tako, da piksel povpreči samo s piksli na isti strani roba – mreža se je sama naučila '
        'principa glajenja z ohranjanjem robov.',
        'Na fotografijah ohrani izrazite robove (oči, obrisi), odstrani pa tudi fine teksture (dlaka, brki, les), '
        'ker v učnih slikah teksture ni bilo („oljna slika“).',
    ])


def sec_orodja(D):
    D.h('2 Uporabljena orodja in knjižnice', 1)
    D.p('Naloga je izdelana v programskem jeziku **Python 3.14** v virtualnem okolju `.venv`. Učenje je potekalo '
        'na grafični kartici **NVIDIA GeForce RTX 5070 Laptop GPU** prek knjižnice PyTorch 2.11.0 s podporo CUDA 12.8 '
        '(izpis v zvezku: `PyTorch 2.11.0+cu128 | naprava: cuda`).')
    D.table(['Orodje / knjižnica', 'Za kaj', 'Uporabljene funkcije in razredi'], [
        ['**PyTorch** (`torch`)', 'gradnja in učenje nevronske mreže, računanje na GPU',
         '`nn.Module`, `nn.Conv2d`, `nn.BatchNorm2d`, `nn.Dropout2d`, `nn.ReLU`, `nn.Softmax`, `nn.Identity`, '
         '`nn.Sequential`, `nn.MSELoss`, `nn.L1Loss`, `optim.Adam`, `optim.AdamW`, '
         '`lr_scheduler.CosineAnnealingLR`, `torch.no_grad`, `torch.save/load`, `F.mse_loss`'],
        ['**CUDA / cuDNN**', 'vzporedno računanje konvolucij na grafični kartici',
         '`torch.device("cuda")`, `.to(device)`, `torch.backends.cudnn.benchmark = True`'],
        ['**OpenCV** (`cv2`)', 'risanje likov z anti-aliasingom, klasični filtri, branje slik',
         '`cv2.fillPoly`, `cv2.ellipse`, `cv2.line` (`LINE_AA`, `shift`), `cv2.GaussianBlur`, `cv2.medianBlur`, '
         '`cv2.bilateralFilter`, `cv2.imread`, `cv2.cvtColor(BGR2RGB)`'],
        ['**NumPy**', 'delo s slikami kot tabelami, naključna števila, metrike',
         '`np.random.default_rng` (`uniform`, `integers`, `normal`, `shuffle`), `np.clip`, `np.arctan2`, '
         '`np.argsort`, `np.stack`, `np.log10`, `np.fft.fft2`'],
        ['**Matplotlib**', 'prikaz slik, grafov učenja, filtrov in uteži', '`plt.subplots`, `imshow`, `plot`, `hist`, `scatter`'],
        ['**scikit-image**', 'proste testne fotografije', '`skimage.data.chelsea`, `astronaut`, `coffee`'],
        ['**torchinfo**', 'povzetek arhitekture: oblike tenzorjev in število parametrov', '`torchinfo.summary`'],
        ['**Jupyter / nbconvert**', 'poročilo kot zvezek in izvoz v HTML', '`jupyter nbconvert --to html`'],
        ['**pytest**', 'avtomatski testi pravilnosti funkcij', '`python -m pytest tests` (29 testnih funkcij)'],
    ], 'Uporabljena orodja in knjižnice.', widths=[3.6, 4.6, 7.8], size=10)
    D.p('**Zakaj GPU?** Ena slika 256 × 256 zahteva približno 3,3 milijarde množenj-seštevanj (torchinfo: '
        '„Total mult-adds 3.31 G“), učenje pa 100 000 slik naprej in nazaj. Na grafični kartici se konvolucije '
        'računajo vzporedno na tisočih jedrih, zato je učenje enega modela trajalo okoli 19 minut. Nastavitev '
        '`cudnn.benchmark = True` pove knjižnici cuDNN, naj ob prvem klicu preizkusi več algoritmov konvolucije in '
        'izbere najhitrejšega – to je smiselno, ker so vhodi ves čas enake velikosti.')
    D.p('**Zakaj OpenCV za risanje?** Navodila priporočajo knjižnico z anti-aliasingom. OpenCV ima parameter '
        '`lineType=cv2.LINE_AA` in parameter `shift`, ki omogoča podajanje koordinat z ulomki piksla. Pozor: '
        'OpenCV pri branju slik uporablja vrstni red kanalov **BGR**, zato fotografije po `cv2.imread` pretvorimo '
        'v RGB s `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)`. Pri risanju to ni pomembno, ker so barve naključne.')


def sec_teorija(D):
    D.h('3 Teoretično ozadje', 1)

    D.h('3.1 Digitalna slika', 2)
    D.p('Digitalna barvna slika je tridimenzionalna tabela velikosti **H × W × 3** (višina, širina, kanali R, G, B). '
        'Vsak element je svetlost enega barvnega kanala v enem pikslu. Pri 8-bitnih slikah so vrednosti cela števila '
        '0–255; v nalogi jih delimo z 255 in delamo s števili s plavajočo vejico (`float32`) v intervalu **[0, 1]**. '
        'Tako so šum (σ = 0,1–0,3), metrike (MAX = 1) in izhod mreže na isti skali, mreža pa se lažje uči, ker so '
        'vhodi majhni in podobnega reda velikosti.')
    D.p('NumPy in OpenCV hranita sliko v obliki (H, W, C), PyTorch pa pričakuje tenzor oblike **(B, C, H, W)** – '
        'B je število slik v paketu (batch). Zato v funkciji `to_tensor` osi premešamo s `transpose(0, 3, 1, 2)`, '
        'v `to_image` pa nazaj s `transpose(1, 2, 0)`.')

    D.h('3.2 Modeli šuma', 2)
    D.p('**Aditivni Gaussov šum** je neodvisen od signala: vsakemu pikslu in kanalu prištejemo naključno vrednost iz '
        'normalne porazdelitve. Tak šum nastane npr. zaradi termičnega šuma senzorja in elektronike.')
    D.eq('y = x + n,     n ~ N(0, σ^{2}),     σ ∈ [0,1; 0,3]')
    D.p('**Multiplikativni (pegast, speckle) šum** sliko množi z naključnim faktorjem okoli 1. Značilen je za '
        'koherentno slikanje (ultrazvok, radar SAR, laserske slike). Napaka je sorazmerna svetlosti:')
    D.eq('y = x · n,     n ~ N(1, σ^{2}),     y − x = x · (n − 1),     std(y − x) = σ · x')
    D.p('Zato pri multiplikativnem šumu **črna ostane črna**, svetle površine pa so najbolj zašumljene. Pri istem σ je '
        'multiplikativni šum v povprečju šibkejši: srednja kvadratna napaka je σ^{2}·E[x^{2}] namesto σ^{2}, '
        'povprečna vrednost x^{2} pa je pri naših slikah približno 0,3. Zato ima zašumljena slika pri '
        'multiplikativnem šumu za okoli 5 dB višji PSNR (20,3 dB proti 15,5 dB).')
    D.p('**Omejitev (clip) na [0, 1].** Po dodajanju šuma lahko dobimo vrednosti, kot sta −0,2 ali 1,3, ki niso '
        'veljavne svetlosti (tudi prava kamera svetlosti ne more zapisati zunaj svojega razpona – saturira). Zato '
        'rezultat omejimo z `np.clip(..., 0, 1)`. Posledici:')
    D.bullets([
        'napaka je ob robovih intervala (x blizu 0 ali 1) manjša od σ, ker clip odreže del šuma (zato je izmerjeni '
        'PSNR zašumljenih slik nekoliko višji od teoretičnega 10·log_{10}(1/σ^{2}) – npr. 14 dB pri σ = 0,2),',
        '**pristranskost (bias):** v zelo temnem področju clip odreže samo negativne vrednosti šuma, pozitivne '
        'ostanejo, zato se povprečna svetlost temnih površin zviša (v svetlih se zniža). Šum po clipu nima več '
        'povprečja 0. Mreža mora to popraviti – tega navaden povprečni filter ne zna.',
    ])

    D.h('3.3 Klasično odstranjevanje šuma', 2)
    D.p('Osnovna ideja: šum je neodvisen od piksla do piksla, signal pa je v okolici podoben. Če povprečimo N pikslov '
        'z enako vrednostjo, se standardni odklon šuma zmanjša za faktor √N (npr. pri 121 pikslih okna 11 × 11 za '
        '11-krat). Težava je, da povprečenje čez rob zmeša dve različni barvi in rob zabriše.')
    D.bullets([
        '**Povprečni (škatlasti) filter:** vsi piksli v oknu imajo enako utež. Močno gladi, zabriše robove.',
        '**Gaussov filter:** uteži padajo z razdaljo po Gaussovi funkciji, G(u, v) ∝ exp(−(u^{2} + v^{2}) / 2s^{2}). '
        'Gladi „lepše“ (brez izrazitih artefaktov), a robove še vedno zabriše. V nalogi: `cv2.GaussianBlur(5×5, 1,2)`.',
        '**Medianin filter:** nelinearen; izhod je mediana vrednosti v oknu. Odlično odstrani impulzni šum (sol in poper) '
        'in robove ohranja bolje kot povprečje, a zaobli vogale in uniči tanke črte. V nalogi: `cv2.medianBlur(5)`.',
        '**Bilateralni filter:** utež soseda je produkt prostorske uteži (bližina) in barvne uteži (podobnost vrednosti): '
        'w = exp(−d^{2}/2σ_{s}^{2}) · exp(−(I_{p} − I_{q})^{2}/2σ_{r}^{2}). Piksli na drugi strani roba imajo drugačno barvo, '
        'zato dobijo majhno utež in rob ostane oster. Slabost: pri močnem šumu se razlike zaradi šuma ne ločijo od robov, '
        'parameter σ_{r} pa je fiksen. V nalogi: `cv2.bilateralFilter(9, 0,3, 4)`.',
    ])

    D.h('3.4 Glajenje z ohranjanjem robov', 2)
    D.p('Metode glajenja z ohranjanjem robov (edge-preserving smoothing) uporabljajo **različne mehanizme**, a imajo '
        'skupno idejo: **ne povprečiti čez rob**. Pozor – ne delujejo vse z „usmerjenim filtrom“:')
    D.bullets([
        '**Bilateralni filter** – sosede uteži glede na prostorsko razdaljo **in** razliko v barvi; piksli z druge strani '
        'roba imajo drugačno barvo in zato majhno utež.',
        '**Kuwahara filter** – okno okoli piksla razdeli na več podoken (npr. 4 kvadrante), v vsakem izračuna povprečje in '
        'varianco ter vzame povprečje podokna z **najmanjšo varianco**. Ob robu je to podokno, ki ne seka roba (leži na eni '
        'strani), zato se rob ne zabriše. Naša mreža se je naučila podobnih **enostranskih** filtrov.',
        '**Anizotropna difuzija (Perona–Malik)** – slika se iterativno „razliva“ kot toplota, a se difuzija **upočasni** tam, '
        'kjer je gradient velik (rob). Usmerjene različice (coherence-enhancing diffusion) gladijo izrecno **vzdolž** roba.',
        '**Vodeni filter (guided filter)** – izhod je lokalno linearna funkcija vodilne slike; robovi vodilne slike se '
        'prenesejo v izhod.',
        '**Usmerjeno (anizotropno) filtriranje** – za vsak piksel se oceni orientacija roba v okolici (npr. iz gradientov ali '
        'strukturnega tenzorja); če je rob blizu, se piksel zgladi s filtrom, **poravnanim vzporedno z robom**, sicer z '
        'okroglim filtrom. **Temu modelu je mreža iz navodil najbližje.**',
    ])
    D.note('**Povezava z našo mrežo:** prva veja ponuja nabor 8 filtrov (smeri in oblike se nauči sama), druga veja pa za '
           'vsak piksel oceni, kateri filter je primeren – to je naučena različica „izberi filter glede na lokalni rob“. '
           'Efektivni filter v pikslu p je Σ_{k} w_{k}(p)·f_{k}, torej prostorsko spremenljiv (adaptiven) linearni filter.')

    D.h('3.5 Konvolucija, korelacija, robovi slike', 2)
    D.p('Dvodimenzionalna diskretna **korelacija** jedra K velikosti (2r+1) × (2r+1) s sliko I je')
    D.eq('(K * I)(i, j) = Σ_{u=−r..r} Σ_{v=−r..r} K(u, v) · I(i + u, j + v)')
    D.p('**Konvolucija** je enaka, le da je jedro zrcaljeno (I(i − u, j − v)). `nn.Conv2d` v PyTorchu dejansko računa '
        'korelacijo. Za naučene filtre to ni pomembno (mreža bi se naučila zrcaljeno jedro), pomembno pa je pri '
        'interpretaciji: utež na položaju (u, v) v prikazanem filtru množi piksel, ki je za (u, v) odmaknjen od središča. '
        'Filter z utežmi desno od središča torej povprečuje piksle desno od trenutnega piksla.')
    D.p('**Jedro (kernel)** so uteži filtra. Pri jedru 11 × 11 je r = 5. Da izhod ostane enako velik kot vhod, sliko na '
        'robovih razširimo (padding) za r = 5 pikslov na vsaki strani – to je „same“ padding. Načini razširitve:')
    D.bullets([
        '**zero** – dodane vrednosti so 0 (črna). Povprečenje ob robu slike bi vključilo črne piksle in robovi izhoda bi '
        'potemneli.',
        '**reflect** – zrcaljenje slike čez rob (brez podvajanja robnega piksla): …, x2, x1, | x0, x1, x2, … Dodane vrednosti '
        'so podobne vsebini, zato ni temnega okvirja. To smo uporabili v prvi veji.',
        '**replicate** – ponavljanje robnega piksla; **circular** – ovijanje slike.',
    ])
    D.p('**Receptivno polje** je območje vhodne slike, ki vpliva na en izhodni piksel. Ena konvolucija 3 × 3 ima polje 3 × 3, '
        'vsaka naslednja ga poveča za 2. Druga veja ima 6 konvolucij 3 × 3 (3 bloki × 2), zato je njeno receptivno polje '
        '1 + 6 · 2 = **13 × 13** pikslov (konvolucije 1 × 1 ga ne povečajo). Prva veja ima polje 11 × 11. Druga veja torej '
        '„vidi“ dovolj okolice, da prepozna, ali je v območju filtra rob in na kateri strani je.')

    D.h('3.6 Konvolucijske nevronske mreže in aktivacijske funkcije', 2)
    D.p('Konvolucijski sloj `Conv2d(C_in, C_out, k)` ima C_{out} filtrov, vsak velikosti C_{in} × k × k, ter po želji '
        'pristranskost (bias). Število parametrov je')
    D.eq('(C_{in} · k · k + 1) · C_{out}     (brez »+1«, če bias=False)')
    D.p('Isti filter se uporabi na vseh položajih slike (deljenje uteži), zato je sloj neodvisen od velikosti slike in ima '
        'malo parametrov. Mreža, ki ima samo konvolucije (brez polno povezanih slojev), je **polno konvolucijska** in deluje '
        'na slikah poljubne velikosti – zato smo lahko mrežo uporabili na fotografijah 451 × 300 ali 600 × 400.')
    D.p('**Aktivacijska (prenosna) funkcija** se uporabi po linearnem sloju. **Linearna** aktivacija pomeni f(z) = z (ni '
        'aktivacije): izhod je čista utežena vsota vhodov. Zaporedje linearnih slojev je še vedno linearno, zato za '
        'zapletene odvisnosti potrebujemo **nelinearne** aktivacije. **ReLU** f(z) = max(0, z) je najpogostejša: preprosta, '
        'hitra, za z > 0 ima odvod 1 (gradient ne izginja kot pri sigmoidi), negativne vrednosti postavi na 0.')
    D.p('V nalogi ima prva veja **linearno** aktivacijo, ker mora biti vsak filter klasičen linearni filter (utežena vsota '
        'pikslov, lahko tudi z negativnimi utežmi). Nelinearnost celotne mreže pride iz druge veje: uteži w_{k}(p) so '
        'nelinearna funkcija slike, izhod pa je produkt uteži in filtriranih slik.')

    D.h('3.7 Batch normalizacija in Dropout', 2)
    D.p('**Batch normalizacija (BatchNorm2d)** vsak kanal normalizira s povprečjem μ in varianco σ^{2}, izračunanima preko '
        'paketa in vseh pikslov, nato pa ga skalira in premakne z naučljivima parametroma γ in β:')
    D.eq('ŷ = γ · (z − μ) / √(σ^{2} + ε) + β')
    D.bullets([
        'V **učnem načinu** (`model.train()`) uporablja statistike trenutnega paketa in hkrati posodablja drseče povprečje '
        '(running mean, running var; momentum 0,1).',
        'V **evalvacijskem načinu** (`model.eval()`) uporablja shranjeni drseči statistiki, zato je izhod deterministična '
        'funkcija ene slike in neodvisen od drugih slik v paketu. Zato pred testiranjem vedno pokličemo `model.eval()`.',
        'Učinek: stabilnejše in hitrejše učenje (aktivacije ostanejo na podobni skali), dopušča večjo stopnjo učenja, '
        'blago regularizira. Parametri: 2 na kanal (γ, β) = 64 za 32 kanalov.',
    ])
    D.p('**Dropout** med učenjem naključno izklopi (postavi na 0) del nevronov z verjetnostjo p, preostale pa poveča za '
        '1/(1 − p). `Dropout2d` izklaplja cele kanale. Namen je regularizacija – preprečevanje prekomernega prileganja. V '
        'evalvacijskem načinu je izklopljen. V poskusih je bil Dropout (p = 0,1) najslabši (27,4 dB), ker prekomernega '
        'prileganja ni (podatki so neskončni), dodatni šum v izbiri uteži pa učenje le moti.')

    D.h('3.8 ResNet in residual povezava', 2)
    D.p('ResNet blok namesto preslikave H(x) uči **popravek** F(x), izhod pa je F(x) + x (residual / skip povezava). '
        'Razlogi:')
    D.bullets([
        '**Tok gradienta:** odvod vsote je ∂(F(x) + x)/∂x = ∂F/∂x + 1. Gradient po skip povezavi teče nespremenjen do '
        'zgodnjih slojev, zato ne izgine (problem izginjajočega gradienta) in globoke mreže se lažje učijo.',
        '**Lažje učenje:** če je blok nepotreben, mora mreža le postaviti F(x) ≈ 0, kar je lažje kot naučiti se identitete.',
        '**Ohranjanje informacije:** vhodne značilke (npr. lokalni kontrast) gredo neposredno naprej.',
    ])
    D.p('Vsota zahteva enako število kanalov. Prvi blok ima vhod 3 kanale (RGB) in izhod 32, zato skip povezavo '
        'prilagodimo s konvolucijo **1 × 1** (3 → 32, 128 parametrov), pri drugih dveh blokih je skip identiteta.')

    D.h('3.9 Konvolucija 1 × 1', 2)
    D.p('Konvolucija 1 × 1 ne gleda sosednjih pikslov: v vsakem pikslu posebej naredi linearno kombinacijo vhodnih kanalov '
        '(kot polno povezan sloj, uporabljen na vsakem pikslu). Uporabljamo jo za spremembo števila kanalov: v skip '
        'povezavi (3 → 32) in v klasifikatorju (32 značilk → 8 razredov, (32 + 1) · 8 = 264 parametrov).')

    D.h('3.10 Softmax', 2)
    D.p('Softmax pretvori vektor poljubnih realnih števil z_{1}, …, z_{K} (logitov) v verjetnostno porazdelitev:')
    D.eq('w_{k} = exp(z_{k}) / Σ_{j=1..K} exp(z_{j}),     w_{k} > 0,     Σ_{k} w_{k} = 1')
    D.p('V nalogi je K = 8 in softmax deluje **za vsak piksel posebej** preko dimenzije kanalov (`dim=1`). Rezultat je 8 '
        'map uteži, ki se v vsakem pikslu seštejejo v 1 (v zvezku preverjeno: vsota uteži 1,0000). Lastnosti, zaradi '
        'katerih je primeren:')
    D.bullets([
        'uteži so nenegativne in se seštejejo v 1 – izhod je **konveksna kombinacija** filtriranih slik; če ima vsak filter '
        'vsoto uteži ≈ 1, kombinacija ohrani povprečno svetlost,',
        'je **mehka in odvedljiva** različica izbire (argmax ni odvedljiv); mreža lahko izbere en filter (utež ≈ 1) ali '
        'zvezno meša več filtrov – podobno kot mehanizem pozornosti (attention) po pikslih,',
        'večja razlika med logiti pomeni bolj „odločno“ izbiro; konstanta, prišteta vsem logitom, rezultata ne spremeni.',
    ])

    D.h('3.11 Funkcije izgube', 2)
    D.p('Za sliko z N vrednostmi (piksli × kanali), čisto sliko x in izhod mreže ŷ:')
    D.eq('MSE = (1/N) Σ (x − ŷ)^{2}          RMSE = √MSE          MAE = (1/N) Σ |x − ŷ|')
    D.bullets([
        '**MSE** močno kaznuje velike napake (kvadrat). Je optimalna (največje verjetje) pri Gaussovem šumu in je neposredno '
        'povezana s PSNR, zato z MSE optimiziramo prav metriko, ki jo poročamo. Minimum MSE je pogojno povprečje.',
        '**RMSE** ima isti minimum kot MSE (koren je monotona funkcija), le gradient je drugače skaliran (deljen z 2·RMSE). '
        'Adam s prilagodljivo velikostjo koraka to razliko v skali gradienta večinoma izravna, zato je v poskusu RMSE dala '
        'skoraj enak rezultat kot MSE (28,94 proti 29,03 dB). V kodi dodamo 1e-12 pod koren, da gradient pri napaki 0 ni '
        'neskončen.',
        '**MAE (L1)** kaznuje napake linearno, je robustnejša na osamelce, minimum je pogojna mediana; pogosto ohrani '
        'nekoliko ostrejše robove. V poskusu je dala za 0,8 dB nižji PSNR kot MSE.',
    ])

    D.h('3.12 Učenje: gradientni spust, Adam, AdamW, stopnja učenja', 2)
    D.p('Mreža ima parametre θ (uteži filtrov, BN parametre …). Učenje minimizira izgubo L(θ) z **gradientnim spustom**: '
        'θ ← θ − η · ∇L(θ), kjer je η **stopnja učenja** (learning rate). Gradient izračunamo z **vzvratnim razširjanjem '
        '(backpropagation)** – verižnim pravilom od izhoda proti vhodu; PyTorch to naredi samodejno z `loss.backward()`. '
        'Gradient računamo na paketu (batch) 16 slik – to je **stohastični** gradientni spust; en posodobitveni korak = en '
        'paket.')
    D.p('**Adam** za vsak parameter vzdržuje drseče povprečje gradienta (moment m, β_{1} = 0,9) in kvadrata gradienta '
        '(v, β_{2} = 0,999) ter korak normalizira:')
    D.eq('m ← β_{1}m + (1 − β_{1})g,   v ← β_{2}v + (1 − β_{2})g^{2},   θ ← θ − η · m̂ / (√v̂ + ε)')
    D.p('(m̂, v̂ sta popravka pristranskosti začetnih vrednosti.) Vsak parameter ima tako svojo prilagojeno velikost '
        'koraka, kar je robustno in hitro. **AdamW** doda **ločeno slabljenje uteži** (decoupled weight decay): '
        'θ ← θ − η·λ·θ se izvede neposredno na utežeh, ne prek gradienta (pri navadnem Adamu z L2 se ta člen deli z √v̂ '
        'in je za različne parametre različno močan). Privzeti λ v PyTorchu je 0,01, zato je pri lr = 1e-3 slabljenje na korak '
        'le η·λ = 1e-5 (zelo majhno). V naših poskusih sta Adam in AdamW dala enak rezultat (29,03 dB): učinek slabljenja je '
        'majhen, regularizacija pa ob neskončnih (sproti generiranih) podatkih tudi ni potrebna.')
    D.p('**Stopnja učenja:** prevelika povzroči nestabilnost (nihanje, pri 3e-3 je val PSNR nihal in padel na 27,9 dB), '
        'premajhna počasno učenje (3e-4: 28,2 dB po 1000 korakih). **Kosinusno zmanjševanje (cosine annealing)** stopnjo '
        'učenja zvezno zmanjšuje od η_{max} do η_{min} po polovici kosinusa:')
    D.eq('η_{t} = η_{min} + ½ (η_{max} − η_{min}) (1 + cos(π t / T))')
    D.p('Na začetku so koraki veliki (hiter napredek), na koncu majhni (uteži se umirijo v minimumu, manj nihanja). '
        'V končnem učenju: η_{max} = 1e-3, η_{min} = 5e-5 (5 %), T = 6250 korakov.')
    D.fig(IMG / 'lr_cosine.png', 'Potek stopnje učenja pri končnem učenju (kosinusno zmanjševanje).', 12)
    D.p('**Velikost paketa** 16: dovolj za stabilno oceno gradienta in BatchNorm statistik, hkrati pa porabi zmerno '
        'pomnilnika GPU (torchinfo oceni ~235 MB za prehod naprej in nazaj ene slike).')

    D.h('3.13 Metriki SNR in PSNR', 2)
    D.p('Obe metriki merita razmerje med „koristno“ močjo in močjo napake v decibelih (logaritemska skala). Naj bo x čista '
        'slika, x̂ ocenjena (zašumljena ali filtrirana) slika in N število vrednosti:')
    D.eq('SNR = 10 · log_{10}( Σ x^{2} / Σ (x − x̂)^{2} )  [dB]')
    D.eq('PSNR = 10 · log_{10}( MAX^{2} / MSE ),   MSE = (1/N) Σ (x − x̂)^{2},   MAX = 1')
    D.bullets([
        '**Več je bolje.** Enaki sliki dasta neskončno vrednost (v kodi napako omejimo na ≥ 1e-12).',
        '**PSNR ↔ MSE:** MSE = 10^{−PSNR/10}. Razlika ΔdB pomeni razmerje napak 10^{Δ/10}: **+3 dB ≈ polovica MSE**, '
        '+10 dB = 10-krat manjši MSE, +14,6 dB ≈ 29-krat manjši MSE (≈ 5,4-krat manjša RMS napaka).',
        '**SNR** primerja napako z energijo **signala** (odvisen od svetlosti slike), **PSNR** z **največjo možno** vrednostjo '
        '(neodvisen od vsebine). Zato je PSNR primernejši za primerjavo med slikami.',
        '**Zakaj je SNR ≈ PSNR − 5 dB?** Velja SNR − PSNR = 10·log_{10}((1/N) Σ x^{2}). Povprečna energija naših slik je '
        '(1/N) Σ x^{2} ≈ 0,3, 10·log_{10}(0,3) ≈ −5,2 dB. Razlika je za vsako sliko drugačna (odvisna od svetlosti). '
        'Pri **aditivnem** šumu (napaka neodvisna od svetlosti) ima zato SNR večji raztros kot PSNR (± 2,89 proti ± 2,42 dB). '
        'Pri **multiplikativnem** šumu je obratno: napaka je sorazmerna svetlosti, zato je razmerje signal/šum stabilnejše '
        'od PSNR (± 2,58 proti ± 2,83 dB).',
    ])


def sec_impl(D):
    D.h('4 Implementacija po delih', 1)
    D.p('Koda je razdeljena v štiri .py datoteke, zvezek `porocilo.ipynb` pa jih uvozi, prikaže njihovo izvorno kodo '
        '(`inspect.getsource`) in izvede analize. Spodnji izseki so dobesedno prepisani iz datotek.')

    # ------------------------------------------------------------------ generate_image
    D.h('4.1 generate_image.py – generiranje učnih slik', 2)
    D.h('Sub-pikselske koordinate (shift = 4)', 3)
    D.code(lines_of('generate_image.py', '_SHIFT = 4', '_SCALE = 1') + '\n\n' +
           code_of('generate_image.py', '_fixed') + '\n\n' + code_of('generate_image.py', '_point'))
    D.bullets([
        'OpenCV riše le s celoštevilskimi koordinatami. Parameter `shift=4` pove, da so koordinate podane v enotah '
        '1/2^{4} = 1/16 piksla (fiksna vejica).',
        '`_fixed` realne koordinate pomnoži s 16, zaokroži in pretvori v `int32` (tip, ki ga zahteva `fillPoly`).',
        '`_point` naredi isto za eno točko in vrne nabor (tuple) celih števil, ki ga zahtevata `ellipse` in `line`.',
        'Brez tega bi bila oglišča „prilepljena“ na mrežo pikslov; s sub-pikselsko natančnostjo anti-aliasing da '
        'resnično gladke, naravne robove z vmesnimi vrednostmi (kot pri fotografiji, kjer rob pade sredi piksla).',
    ])
    D.h('Naključna barva in poligoni (trikotnik, štirikotnik)', 3)
    D.code(code_of('generate_image.py', 'random_color') + '\n\n' + code_of('generate_image.py', 'draw_polygon'))
    D.bullets([
        '`random_color`: tri cela števila 0–255 (`integers(0, 256)` – zgornja meja ni vključena).',
        'Središče (cx, cy) je kjerkoli v sliki, polmer r med 15 px in 35 % manjše stranice; točke so naključno v kvadratu '
        '[cx − r, cx + r] × [cy − r, cy + r]. Tako liki niso razvlečeni čez celo sliko in so različnih velikosti.',
        '**Urejanje po kotu:** `np.arctan2` izračuna kot vsake točke glede na težišče točk, `argsort` jih uredi po kotu. '
        'Poligon, katerega oglišča obhodimo po kotu okoli notranje točke, je enostaven – stranice se ne sekajo (sicer bi '
        'štirikotnik lahko postal „metuljček“). Pri trikotniku to ni potrebno, ne škodi pa.',
        '`cv2.fillPoly` nariše zapolnjen poligon z `LINE_AA` (anti-aliasing) in `shift`.',
        '`draw_triangle` in `draw_quadrilateral` le pokličeta `draw_polygon` s 3 oziroma 4 točkami.',
    ])
    D.h('Elipsa', 3)
    D.code(code_of('generate_image.py', 'draw_ellipse'))
    D.bullets([
        'Naključno središče, polosi med 5 px in 25 % stranice, kot rotacije 0–180° (elipsa je simetrična, zato 180° zadošča).',
        'Argumenta `0, 360` sta začetni in končni kot loka (cela elipsa), `thickness=-1` pomeni zapolnjeno.',
    ])
    D.h('Zvezda', 3)
    D.code(code_of('generate_image.py', 'draw_star'))
    D.bullets([
        '4 ali 5 krakov (`integers(4, 6)`), osnovna dolžina med 15 px in 30 % stranice.',
        'Koti krakov: naključen začetni zasuk + enakomeren razmik 2π/n + naključni odmik ±0,3 rad; dolžina vsakega kraka '
        'je 70–100 % osnovne. Zvezde so tako raznolike, a še prepoznavne.',
        'Vsak krak je črta `cv2.line` od središča do konice, debeline 1–4 px. Zvezde v sliko dodajo **tanke črte** – '
        'najzahtevnejši primer za glajenje, saj jih velik filter hitro zabriše.',
    ])
    D.h('Celotna slika', 3)
    D.code(code_of('generate_image.py', 'generate_image'))
    D.bullets([
        'Prazna slika `uint8` se v celoti pobarva z naključno barvo ozadja.',
        'Seznam likov (privzeto 5 + 5 + 5 + 5 = 20) se naključno premeša, zato noben tip lika ni vedno zgoraj in liki se '
        'med seboj prekrivajo v vseh kombinacijah.',
        'Vsak lik dobi svojo barvo (klic `random_color` znotraj risalne funkcije).',
        'Na koncu pretvorba v `float32` in deljenje z 255 → vrednosti v [0, 1]. Vse funkcije sprejmejo `rng` '
        '(generator naključnih števil), kar omogoča ponovljivost (isto seme → ista slika).',
    ])
    D.fig(IMG / 'nb_04.jpg', 'Primeri učnih slik: vsaka vsebuje 5 trikotnikov, 5 štirikotnikov, 5 elips in 5 zvezd.')
    D.fig(IMG / 'nb_05.jpg', 'Povečan izsek 48 × 48: zaradi anti-aliasinga imajo robovi vmesne vrednosti, niso stopničasti.', 12)

    # ------------------------------------------------------------------ generate_noise
    D.h('4.2 generate_noise.py – šum', 2)
    D.code(lines_of('generate_noise.py', 'SIGMA_MIN = 0.1', 'SIGMA_MAX') + '\n\n' +
           code_of('generate_noise.py', 'random_sigma') + '\n\n' +
           code_of('generate_noise.py', 'noise_add') + '\n\n' +
           code_of('generate_noise.py', 'noise_mul'))
    D.bullets([
        '`random_sigma` izbere σ enakomerno iz [0,1; 0,3] – **za vsako sliko posebej** (v zvezku preverjeno na 10 000 '
        'vzorcih: min 0,100, max 0,300, povprečje 0,200).',
        '`rng.normal(mean, std, size=img.shape)` ustvari neodvisno vrednost za vsak piksel **in vsak kanal** (barvni šum).',
        'Aditivni: prištejemo šum s povprečjem 0; multiplikativni: množimo s šumom s povprečjem 1.',
        '`np.clip(..., 0.0, 1.0)` vrednosti omeji na veljavno območje; rezultat je spet `float32`. Vhodna slika se ne '
        'spremeni (NumPy ustvari novo tabelo).',
        'Mreža σ ne dobi kot vhod – mora ga oceniti sama iz slike (slepo odstranjevanje šuma znotraj razpona).',
    ])
    D.fig(IMG / 'nb_06.jpg', 'Aditivni (zgoraj) in multiplikativni šum (spodaj) pri σ = 0,1, 0,2 in 0,3. Multiplikativni '
          'šum je v temnih predelih komaj viden.')
    D.fig(IMG / 'nb_07.jpg', 'Standardni odklon napake v odvisnosti od svetlosti piksla (σ = 0,2, po clipu): aditivni '
          'šum je ≈ σ, ob robovih intervala manjši zaradi clipa; multiplikativni narašča linearno (σ·x).', 11)

    # ------------------------------------------------------------------ mreža
    D.h('4.3 neural_network.py – arhitektura EPSFilterNet', 2)
    D.p(f'Ime EPSFilterNet pomeni Edge Preserving Smoothing Filter Network. Slika {D.fig_n + 1} prikazuje celotno arhitekturo '
        'z oblikami tenzorjev.')
    D.fig(IMG / 'arhitektura.png', 'Shema arhitekture EPSFilterNet z oblikami tenzorjev (B = število slik v paketu).', 16)

    D.h('ResNetBlock', 3)
    D.code(code_of('neural_network.py', 'ResNetBlock', 'def __init__'))
    D.bullets([
        '`norm` je majhna tovarna slojev: glede na `use_dropout` ustvari `Dropout2d(p)` ali `BatchNorm2d(c)` – tako lahko '
        'v poskusih zamenjamo BatchNorm za Dropout brez spreminjanja ostale kode (navodila dovoljujeta oboje).',
        'Dve konvoluciji 3 × 3 s `padding="same"` (velikost se ohrani).',
        'Skip povezava: identiteta, če je število kanalov enako, sicer konvolucija 1 × 1 (prvi blok 3 → 32).',
        '`forward`: Conv → BN → ReLU → Conv → BN, nato prištejemo skip(x) in šele na koncu ReLU (kot v izvirnem ResNetu). '
        'Če bi ReLU uporabili pred seštevanjem na obeh vejah, bi popravek F(x) lahko le povečeval vrednosti.',
    ])

    D.h('Konstruktor EPSFilterNet', 3)
    D.code(code_of('neural_network.py', 'EPSFilterNet.__init__'))
    D.bullets([
        '`filter_0 = Conv2d(1, n_filts, 11)`: **en** vhodni kanal, ker vsak barvni kanal filtriramo posebej; 8 izhodnih kanalov '
        '= 8 filtrov. `padding = 11 // 2 = 5` ohrani velikost, `padding_mode="reflect"` prepreči temne robove, `bias=False` – '
        'filter je čista utežena vsota pikslov (bias bi bil konstantni premik svetlosti, ki ga čisti filter nima). '
        'Brez aktivacije → linearna prenosna funkcija.',
        '**Inicializacija:** uteži iz N(1/121, 0,01) – vsak filter je na začetku približno povprečni filter (vsota ≈ 1, izhod '
        'ima pravo svetlost), majhen šum pa poskrbi, da filtri niso enaki in se lahko specializirajo v različne smeri.',
        'Druga veja: zaporedje treh `ResNetBlock` (3 → 32, 32 → 32, 32 → 32), klasifikator `Conv2d(32, 8, 1)` in '
        '`Softmax(dim=1)` – softmax po dimenziji kanalov, torej za vsak piksel posebej.',
    ])

    D.h('Prva veja: filter_branch (trik z reshape)', 3)
    D.code(code_of('neural_network.py', 'EPSFilterNet.filter_branch'))
    D.bullets([
        'Vhod (B, 3, H, W) preoblikujemo v (B·3, 1, H, W): vsak barvni kanal vsake slike postane samostojna enokanalna '
        '„slika“ v paketu. Tako en sam `Conv2d(1, 8)` filtrira vse kanale **ločeno** in z **istimi** 8 filtri – v enem klicu '
        'na GPU, brez zanke po kanalih.',
        'Izhod (B·3, 8, H, W) preoblikujemo nazaj v (B, 3, 8, H, W): za vsako sliko, vsak kanal, 8 filtriranih različic. '
        '`reshape` ne premika podatkov, ker je vrstni red v pomnilniku (slika, kanal) ohranjen.',
    ])
    D.h('Druga veja in združitev', 3)
    D.code(code_of('neural_network.py', 'EPSFilterNet.weight_branch') + '\n\n' +
           code_of('neural_network.py', 'EPSFilterNet.forward'))
    D.bullets([
        '`weight_branch`: ResNet bloki → konvolucija 1 × 1 (8 logitov na piksel) → softmax → (B, 8, H, W).',
        '`weights.unsqueeze(1)` doda os za barvne kanale: (B, 1, 8, H, W). Pri množenju s `filtered` (B, 3, 8, H, W) '
        'PyTorch os velikosti 1 razširi (broadcasting) – **iste uteži za vse tri barvne kanale**.',
        '`.sum(dim=2)` sešteje preko 8 filtrov → (B, 3, H, W). To je natanko „pomnoži z utežmi in seštej preko kanalov za '
        'vsak barvni kanal, nato konkateniraj“ iz navodil – konkatenacija je implicitna, ker so kanali že v svoji osi.',
        'Mreža vrne tudi uteži, da jih lahko prikažemo (karte uporabe filtrov).',
    ])
    D.eq('ŷ_{c}(p) = Σ_{k=1..8} w_{k}(p) · (f_{k} * x_{c})(p),     c ∈ {R, G, B}')

    D.table(['Korak', 'Operacija', 'Oblika tenzorja'], [
        ['vhod', 'x', '1 × 3 × 256 × 256'],
        ['prva veja', '`x.reshape(b * c, 1, h, w)`', '3 × 1 × 256 × 256'],
        ['', '`filter_0` (Conv2d 1→8, 11×11, reflect)', '3 × 8 × 256 × 256'],
        ['', '`reshape(b, c, 8, h, w)`', '1 × 3 × 8 × 256 × 256'],
        ['druga veja', 'ResNetBlock 3→32', '1 × 32 × 256 × 256'],
        ['', 'ResNetBlock 32→32 (×2)', '1 × 32 × 256 × 256'],
        ['', '`classifier` (Conv 1×1, 32→8)', '1 × 8 × 256 × 256'],
        ['', '`softmax(dim=1)`', '1 × 8 × 256 × 256'],
        ['združitev', '`weights.unsqueeze(1)`', '1 × 1 × 8 × 256 × 256'],
        ['', '`filtered * weights` (broadcast)', '1 × 3 × 8 × 256 × 256'],
        ['', '`.sum(dim=2)`', '1 × 3 × 256 × 256'],
    ], 'Oblike tenzorjev za vhod 1 × 3 × 256 × 256 (skladno z izpisom torchinfo v zvezku).', widths=[3, 7.5, 5.5])

    D.table(['Sloj', 'Izračun', 'Parametri'], [
        ['`filter_0` Conv2d(1, 8, 11×11), brez bias', '8 · 1 · 11 · 11', '968'],
        ['Blok 1: conv1 Conv2d(3, 32, 3×3)', '32 · 3 · 9 + 32', '896'],
        ['Blok 1: conv2 Conv2d(32, 32, 3×3)', '32 · 32 · 9 + 32', '9 248'],
        ['Blok 1: 2 × BatchNorm2d(32)', '2 · (32 + 32)', '128'],
        ['Blok 1: skip Conv2d(3, 32, 1×1)', '32 · 3 + 32', '128'],
        ['Blok 2 in blok 3 (vsak)', '2 · 9 248 + 2 · 64', '18 624 (× 2)'],
        ['`classifier` Conv2d(32, 8, 1×1)', '8 · 32 + 8', '264'],
        ['**Skupaj**', '968 + 10 400 + 2 · 18 624 + 264', '**48 880**'],
    ], 'Število parametrov (torchinfo: Total params 48,880; prva veja 968, druga 47 912).', widths=[7, 5.5, 3.5])
    D.p('Opomba: BatchNorm ima poleg 64 naučljivih parametrov še bufferja running mean in running var, ki nista '
        'parametra (ne učita se z gradientom). Mreža je majhna, a računsko zahtevna (3,31 G množenj-seštevanj na sliko), '
        'ker vsi sloji delajo v polni ločljivosti 256 × 256 brez zmanjševanja (pooling).')
    D.p('V zvezku je preverjeno, da izhod ohrani velikost vhoda tudi pri neparnih dimenzijah (101 × 77 → 101 × 77) in da '
        'se uteži v vsakem pikslu seštejejo v 1.')

    # ------------------------------------------------------------------ podatki in učenje
    D.h('4.4 Podatki in učenje (to_tensor, make_batch, nn_train)', 2)
    D.code(code_of('neural_network.py', 'make_batch'))
    D.p('`make_batch` ustvari `batch_size` novih čistih slik (vsaka s 5 liki vsake vrste) in vsaki doda šum s svojim '
        'naključnim σ; vrne par tenzorjev (zašumljene, čiste) oblike (B, 3, 256, 256).')
    D.code(code_of('neural_network.py', 'nn_train', 'model.to(device)', "hist['loss'].append"))
    D.bullets([
        '**Sprotno generiranje:** v vsakem koraku nov paket slik – mreža nikoli ne vidi iste slike dvakrat (neskončna učna '
        'množica), zato **ne more priti do prekomernega prileganja** in ne potrebujemo epoh.',
        '**Validacijska množica** 32 slik je fiksna (seme 12345), da so vrednosti PSNR med koraki primerljive.',
        'En korak: `model.train()` → paket na GPU → napoved → izguba → `zero_grad` (pobriše stare gradiente; '
        '`set_to_none=True` je hitrejši) → `backward` (gradienti) → `optimizer.step()` (posodobitev uteži) → '
        '`scheduler.step()` (nova stopnja učenja).',
        'Število korakov = `n_samples // batch_size` (100 000 / 16 = 6250).',
    ])
    D.code(code_of('neural_network.py', 'nn_train', 'if step % val_every == 0', "hist['val_loss'].append"))
    D.bullets([
        'Vsakih `val_every` korakov: `model.eval()` (BatchNorm uporabi drseče statistike) in `torch.no_grad()` (brez '
        'računanja gradientov – hitreje, manj pomnilnika).',
        'Izhod omejimo na [0, 1] (`clamp`), za vsako sliko izračunamo MSE in iz nje PSNR, nato povprečje.',
    ])

    D.h('4.5 Ovrednotenje (denoise, nn_test, nn_eval, snr, psnr)', 2)
    D.code(code_of('neural_network.py', 'snr') + '\n\n' +
           code_of('neural_network.py', 'psnr'))
    D.p('Računamo v `float64` zaradi natančnosti. `max(err, 1e-12)` prepreči deljenje z 0 (log neskončnosti) pri enakih '
        'slikah.')
    D.code(code_of('neural_network.py', 'denoise'))
    D.p('`denoise` filtrira eno sliko poljubne velikosti: `eval()`, pretvorba v tenzor, prehod skozi mrežo, pretvorba nazaj '
        'v (H, W, 3) z omejitvijo na [0, 1]. Vrne tudi uteži (8, H, W). Dekorator `@torch.no_grad()` izklopi gradiente.')
    D.code(code_of('neural_network.py', 'nn_eval'))
    D.bullets([
        '`nn_eval` generira `n_images` (1000) **novih** slik s semenom 2024 (učenje je uporabljalo semeni 0/1, validacija '
        '12345), jih obdeluje v paketih po 25 in za vsako sliko izračuna SNR in PSNR zašumljene in filtrirane slike.',
        'Klasične filtre v zvezku ovrednotimo z istim semenom, torej na **istih slikah z istim šumom** – primerjava je poštena.',
        '`nn_test` naredi isto za eno sliko in vrne še slike za prikaz.',
    ])
    D.p('Shranjevanje: `save_model` shrani `state_dict` (uteži in BN statistike), zgodovino učenja in konfiguracijo; '
        '`load_model` iz konfiguracije ponovno zgradi enako mrežo, naloži uteži in jo postavi v `eval()`.')

    D.h('4.6 train.py – poskusi in končno učenje', 2)
    D.code(code_of('train.py', 'RMSELoss') + '\n\n' + lines_of('train.py', 'LOSSES = {', 'OPTIMS = {'))
    D.p('RMSE v PyTorchu ni vgrajena, zato je napisana kot koren MSE (+1e-12 zaradi odvoda korena v 0). Slovarja '
        'omogočata izbiro izgube in optimizatorja po imenu.')
    D.code(code_of('train.py', 'run_final', 'for noise_fn in', "batch_size=BATCH, scheduler=sched"))
    D.bullets([
        'Za vsak tip šuma posebej se nauči svoj model (navodila zahtevajo ločeno odstranjevanje aditivnega in '
        'multiplikativnega šuma).',
        '`torch.manual_seed(0)` – enaka začetna inicializacija, ponovljivost.',
        'Kosinusni razpored s `T_max = 6250` korakov in `eta_min = 5e-5`; validacija vsakih 100 korakov.',
        'Parameter `noises` omogoča, da naučimo le izbrane modele (zvezek ga uporabi, če manjka samo en model).',
        'Poskusi (`run_experiments`) uporabijo isto zanko na 7 nastavitvah iz seznama `EXPERIMENTS`, le 16 000 vzorcev '
        '(1000 korakov), aditivni šum in brez razporeda; parameter `only` dovoli ponovno izvesti le izbrane nastavitve, '
        'ostali rezultati v `experiments.json` ostanejo.',
        'Učenje je ločeno v skripto, ker traja dlje (~19 min na model); zvezek modele le naloži (z `RETRAIN = True` bi učil sam).',
    ])

    D.h('4.7 Testi', 2)
    D.p('Datoteka `tests/test_all.py` vsebuje 29 testnih funkcij (pytest), ki preverjajo: obliko, tip in razpon slik; '
        'enobarvno ozadje; da se vsak lik nariše in da so v sliki vsi štirje tipi; da kraki zvezde izhajajo iz središča; '
        'vmesne vrednosti zaradi anti-aliasinga; ponovljivost s semenom; razpon σ in naključnost σ po slikah; povprečje '
        'šuma 0 oziroma 1; clip; sorazmernost multiplikativnega šuma; strukturo obeh vej mreže; ohranjanje velikosti; '
        'residual povezavo; vsoto softmax uteži 1; ujemanje `forward` z ročnim izračunom; tok gradientov; pravilnost '
        'SNR/PSNR na znanih primerih ter da kratko učenje izboljša PSNR.')


def sec_ucenje(D):
    D.h('5 Učenje in poskusi', 1)
    D.h('5.1 Poskusi s parametri učenja', 2)
    D.p('Pred končnim učenjem je bilo primerjanih 7 nastavitev na kratkem učenju (**16 000 vzorcev = 1000 korakov**, '
        'aditivni šum, enaka inicializacija `torch.manual_seed(0)`, enaki učni podatki `seed=0`). Spreminjal se je '
        'po en parameter glede na osnovo (Adam, lr = 1e-3, MSE, BatchNorm).')
    D.table(['Nastavitev', 'Končni val PSNR [dB]', 'Najboljši val PSNR [dB]', 'Čas [s]'], [
        ['AdamW, lr=1e-3, MSE, BN', '29,03', '29,03', '180'],
        ['Adam, lr=1e-3, MSE, BN', '29,03', '29,03', '223'],
        ['Adam, lr=1e-3, RMSE, BN', '28,94', '29,03', '198'],
        ['Adam, lr=1e-3, MAE, BN', '28,25', '28,59', '182'],
        ['Adam, lr=3e-4, MSE, BN', '28,21', '28,21', '213'],
        ['Adam, lr=3e-3, MSE, BN', '27,85', '29,02', '190'],
        ['Adam, lr=1e-3, MSE, Dropout', '27,36', '27,67', '167'],
    ], 'Rezultati poskusov (validacijska množica 32 slik, models/experiments.json).', widths=[6, 3.5, 3.5, 2.5])
    D.fig(IMG / 'nb_08.jpg', 'Učna izguba (levo, drseče povprečje) in validacijski PSNR (desno) za poskuse.')
    D.p('**Ugotovitve:**')
    D.bullets([
        '**Stopnja učenja:** 1e-3 je najboljša. Pri 3e-4 je učenje počasnejše (−0,8 dB po 1000 korakih). Pri 3e-3 je '
        'najboljši PSNR podoben (29,0 dB), a učenje je nestabilno – PSNR niha in je na koncu le 27,9 dB.',
        '**Izguba:** MSE (29,03 dB) in RMSE (28,94 dB) dasta skoraj enak rezultat, ker imata isti minimum (koren je monotona '
        'funkcija); razlikujeta se le v velikosti gradienta, kar Adam s prilagodljivim korakom večinoma izravna. MAE da '
        '0,8 dB manj kot MSE, ker je PSNR izračunan iz MSE; z MSE optimiziramo prav to metriko, pri Gaussovem šumu je MSE '
        'tudi statistično optimalna. Krivulj izgube MSE, RMSE in MAE ni smiselno neposredno primerjati (različne enote).',
        '**Adam : AdamW:** enak rezultat (29,03 dB). AdamW doda ločeno slabljenje uteži (privzeto 0,01), ki je pri lr = 1e-3 '
        'na korak zelo majhno, poleg tega je to regularizacija, ki ob neskončnih podatkih ne pomaga. (Razlika v času je '
        'posledica obremenjenosti računalnika, ne algoritma.)',
        '**BatchNorm : Dropout:** Dropout najslabši (27,4 dB). Naključno izklapljanje kanalov vnaša šum v uteži filtrov, '
        'BatchNorm pa stabilizira in pospeši učenje.',
    ])
    D.note('Izbrana nastavitev za končno učenje: **Adam, lr = 1e-3, MSE, BatchNorm** (+ kosinusno zmanjševanje lr).')

    D.h('5.2 Končno učenje', 2)
    D.table(['Parameter', 'Vrednost'], [
        ['arhitektura', '8 filtrov 11 × 11, ResNet [32, 32, 32], BatchNorm, reflect padding'],
        ['optimizator / lr', 'Adam, 1e-3 → 5e-5 (CosineAnnealingLR)'],
        ['funkcija izgube', 'MSE'],
        ['paket / vzorci / koraki', '16 / 100 000 / 6250'],
        ['validacija', '32 fiksnih slik, vsakih 100 korakov'],
        ['čas učenja', '18,9 min (aditivni), 18,7 min (multiplikativni)'],
        ['končni val PSNR', '30,18 dB (aditivni), 34,94 dB (multiplikativni)'],
    ], 'Konfiguracija končnih modelov (shranjena v .pt datotekah).', widths=[5, 11])
    D.table(['Vzorci', 'Val PSNR – aditivni [dB]', 'Val PSNR – multiplikativni [dB]'], [
        ['16 000', '28,65', '32,21'], ['32 000', '29,50', '34,03'], ['48 000', '29,88', '34,42'],
        ['64 000', '29,74', '34,45'], ['80 000', '30,11', '34,81'], ['96 000', '30,15', '34,78'],
        ['100 000', '30,18', '34,94'],
    ], 'Potek validacijskega PSNR med končnim učenjem (logs/train_final.log).', widths=[4, 6, 6])
    D.fig(IMG / 'nb_09.jpg', 'Končno učenje: učna izguba MSE (levo, log. skala) in validacijski PSNR (desno).')
    D.bullets([
        'Največji del izboljšanja mreža doseže v prvih ~20 000 vzorcih, nato PSNR počasi narašča.',
        'Občasni padci validacijskega PSNR (pri ~17 000 in ~62 000 vzorcih) so posledica posameznih velikih korakov '
        'optimizatorja in sprememb BatchNorm statistik; proti koncu, ko se lr zmanjša, se krivulji umirita.',
        'Izguba pri multiplikativnem šumu je nižja, ker je ta šum pri istem σ šibkejši.',
        'Krivulji se še rahlo dvigujeta – daljše učenje bi prineslo še majhno izboljšanje.',
    ])


def sec_rezultati(D):
    D.h('6 Rezultati', 1)
    D.h('6.1 Ovrednotenje na 1000 generiranih slikah', 2)
    D.p('Vsak model je ovrednoten na 1000 novih slikah z lastnim tipom šuma. Za primerjavo so na istih slikah izračunani '
        'klasični filtri z ročno nastavljenimi parametri za σ ≈ 0,2: Gauss 5 × 5 (σ = 1,2), mediana 5 × 5, bilateralni '
        '(d = 9, σ_{barva} = 0,3, σ_{prostor} = 4).')
    D.table(['Slika', 'SNR [dB]', 'PSNR [dB]'], [
        ['zašumljena', '10,49 ± 2,89', '15,47 ± 2,42'],
        ['Gauss 5×5', '19,14 ± 2,50', '24,12 ± 2,07'],
        ['mediana 5×5', '19,50 ± 2,45', '24,48 ± 1,95'],
        ['bilateralni', '15,73 ± 4,84', '20,71 ± 4,57'],
        ['**nevronska mreža**', '**25,09 ± 3,04**', '**30,07 ± 2,57**'],
    ], 'Aditivni šum, model_noise_add (1000 slik, povprečje ± std). Izboljšanje PSNR: 14,59 ± 1,07 dB '
       '(min 10,31, max 16,91), izboljšanih 100 % slik.', widths=[5.5, 5, 5])
    D.table(['Slika', 'SNR [dB]', 'PSNR [dB]'], [
        ['zašumljena', '15,32 ± 2,58', '20,30 ± 2,83'],
        ['Gauss 5×5', '21,90 ± 1,74', '26,88 ± 1,83'],
        ['mediana 5×5', '22,68 ± 1,94', '27,66 ± 1,86'],
        ['bilateralni', '23,25 ± 4,03', '28,23 ± 4,31'],
        ['**nevronska mreža**', '**29,81 ± 2,36**', '**34,79 ± 2,60**'],
    ], 'Multiplikativni šum, model_noise_mul (1000 slik). Izboljšanje PSNR: 14,49 ± 1,09 dB '
       '(min 10,57, max 16,86), izboljšanih 100 % slik.', widths=[5.5, 5, 5])
    D.fig(IMG / 'nb_10.jpg', 'Aditivni šum: porazdelitev PSNR in SNR ter izboljšanje glede na moč šuma.')
    D.p('**Interpretacija:**')
    D.bullets([
        '**Aditivni:** PSNR 15,5 → 30,1 dB, povprečno +14,6 dB, kar je ≈ 29-krat manjša srednja kvadratna napaka '
        '(10^{1,459} ≈ 28,8). **Multiplikativni:** 20,3 → 34,8 dB, +14,5 dB.',
        'Mreža je **približno 6 dB boljša od najboljšega klasičnega filtra**: za 5,6 dB od mediane pri aditivnem šumu '
        '(30,07 proti 24,48 dB) in za 6,6 dB od bilateralnega filtra pri multiplikativnem šumu (34,79 proti 28,23 dB). Gauss in mediana imata fiksno okno in zabrišeta robove; bilateralni s fiksnim '
        'σ_{barva} = 0,3 pri močnem aditivnem šumu (σ do 0,3) razlik zaradi šuma ne loči od robov in šuma skoraj ne '
        'odstrani (zato ima tudi velik raztros ± 4,6 dB). Pri multiplikativnem šumu, ki je šibkejši, je bilateralni '
        'najboljši klasični filter.',
        'SNR je povsod ≈ 5 dB nižji od PSNR (povprečna energija signala ≈ 0,3 → −5,2 dB). Pri aditivnem šumu ima SNR '
        'večji raztros kot PSNR (razlika je odvisna od svetlosti slike), pri multiplikativnem pa manjšega, ker je napaka '
        'sorazmerna svetlosti in je razmerje signal/šum zato stabilnejše.',
        'Iz razsevnega diagrama: mreža pridobi več pri slikah z močnejšim šumom (nižji PSNR zašumljene slike) – pri '
        'šibkem šumu je napaka že majhna in je manj prostora za izboljšanje.',
    ])

    D.h('6.2 Navzkrižni test', 2)
    D.table(['Model \\ šum', 'noise_add (PSNR šum → filtr.)', 'noise_mul (PSNR šum → filtr.)'], [
        ['model_noise_add', '15,33 → **29,84**', '20,14 → 33,13'],
        ['model_noise_mul', '15,33 → 27,24', '20,14 → **34,60**'],
    ], 'Navzkrižni test na 200 slikah (vsak model na obeh tipih šuma).', widths=[4, 6, 6])
    D.p('Vsak model je najboljši na svojem tipu šuma. Model za aditivni šum na multiplikativnem šumu še vedno dela dobro '
        '(33,1 dB proti 34,6 dB), ker je navajen močnejšega šuma povsod. Model za multiplikativni šum pa na aditivnem šumu '
        'doseže le 27,2 dB (namenski 29,8 dB): med učenjem je videl šibkejši šum in skoraj nič šuma v temnih predelih, '
        'zato tam ne zgladi dovolj.')

    D.h('6.3 Primeri filtriranja', 2)
    D.fig(IMG / 'primeri_add.jpg', 'Aditivni šum: original, zašumljena in filtrirana slika (prva dva primera iz zvezka).', 14)
    D.fig(IMG / 'primeri_mul.jpg', 'Multiplikativni šum: original, zašumljena in filtrirana slika.', 14)
    D.fig(IMG / 'nb_14.jpg', 'Povečan izsek (σ = 0,2): original, zašumljena, bilateralni filter, nevronska mreža; zgoraj '
          'aditivni, spodaj multiplikativni šum.')
    D.p('Mreža odstrani šum na enobarvnih površinah in hkrati ohrani **ostre robove**; tanke črte zvezd ostanejo vidne. '
        'Bilateralni filter pri aditivnem šumu pusti velik del šuma. Napake mreže: rahle nizkofrekvenčne barvne lise na '
        'velikih površinah in nekoliko zaobljeni ostri vogali (filter 11 × 11 vogal „obreže“, ker nobeden od 8 filtrov ni '
        'oblikovan kot ozek kot).')

    D.h('6.4 Naučeni filtri', 2)
    D.p('Prikazane so uteži prve veje (`filter_0.weight`, oblika 8 × 1 × 11 × 11). Rdeče so pozitivne, modre negativne uteži. '
        'Pod vsakim filtrom je amplitudni spekter |FFT| (vsak prikaz je normiran posebej). Branje spektra: **svetla pika v '
        'središču** = nizkoprepustni (gladilni) filter; **podolgovat ali razcepljen** spekter = usmerjen filter; **obroč** = '
        'filter srednje frekvence ojača bolj kot povprečje (DC), torej rahlo izostri. Zamik filtra iz središča spremeni le '
        'fazo, ne amplitude spektra – enostranskosti filtra iz |FFT| ne vidimo, vidimo jo na samih utežeh. Nad filtrom sta vsota uteži Σ (≈ 1 pomeni ohranjanje povprečne '
        'svetlosti) in delež uporabe (povprečna softmax utež na 20 testnih slikah).')
    D.fig(IMG / 'nb_15.jpg', 'Naučeni filtri modela za aditivni šum (zgoraj) in njihovi amplitudni spektri (spodaj).')
    D.table(['Filter', 'Σ', 'Uporaba', 'Opis'], [
        ['0', '1,05', '14 %', 'enostranski – povprečuje desno od središča, levo negativen del'],
        ['1', '1,51', '3 %', 'diagonalen, vsota > 1; redko uporabljen „korekcijski“ filter'],
        ['2', '1,05', '19 %', 'enostranski – levo od središča, desno negativen del'],
        ['3', '1,03', '21 %', 'širok obroč: povprečuje široko okolico, središčna utež je najmanjša in negativna (−0,06) – '
         'zašumljen središčni piksel skoraj izpusti; spekter je obroč'],
        ['4', '1,09', '14 %', 'enostranski – zgoraj'],
        ['5', '1,02', '15 %', 'enostranski – spodaj'],
        ['6', '−0,23', '4 %', 'negativna vsota; uporabljen skoraj samo v črnih predelih (popravek clipa)'],
        ['7', '0,99', '9 %', 'majhen centriran: pozitivno središče, rahlo negativna okolica ≈ identiteta z rahlo '
         'izostritvijo (ne čisto glajenje); tanke črte'],
    ], 'Lastnosti filtrov modela za aditivni šum (vrednosti iz slike v zvezku).', widths=[1.5, 1.6, 2, 10.9])
    D.p('**Interpretacija:**')
    D.bullets([
        'Večina filtrov **ni centriranih** – so **enostranski**: ob robu mreža piksel povpreči le s piksli na isti strani roba, '
        'zato roba ne zabriše. Podobno idejo uporablja Kuwahara filter (povprečje podokna z najmanjšo varianco, ki ne seka '
        'roba).',
        'Več filtrov ima ob pozitivnem delu negativen del na nasprotni strani (npr. 0 in 2). Tak filter je kombinacija '
        'glajenja in odvoda in rob dodatno izostri; v spektru se to vidi kot dva ločena vrha namesto enega.',
        'Filter 3 je širok obroč: povprečuje iz široke okolice, (zašumljen) središčni piksel pa skoraj izpusti (utež −0,06). '
        'Filter 7 je majhen in centriran s pozitivnim središčem in rahlo negativno okolico – približno **identiteta z rahlo '
        'izostritvijo**, zato je tudi njegov spekter obroč. Mreža ga uporablja tam, kjer glajenje ni zaželeno (tanke črte).',
        'Pogosto uporabljeni filtri imajo Σ ≈ 1; filtra 1 (Σ = 1,51) in 6 (Σ = −0,23) sta redko uporabljena korekcijska filtra.',
    ])
    D.fig(IMG / 'nb_16.jpg', 'Naučeni filtri modela za multiplikativni šum in njihovi spektri.')
    D.p('Filtri za multiplikativni šum so zelo podobni: spet enostranski filtri (2 levo, 5 spodaj desno, 4 zgoraj), širok '
        'filter 3 z negativnim središčem ter majhna centrirana filtra 6 in 7 (pozitivno središče, rahlo negativna okolica – '
        'približno identiteta z rahlo izostritvijo, zato je njun spekter obroč). Mreža je torej **neodvisno od tipa šuma '
        'odkrila isti princip**. Razlika: filter 0 je neizoblikovan in zašumljen (Σ = 0,60, uporaba 7 %) – ni se ga naučila '
        'do konca. Skoraj identična filtra (6, 7) sta tu uporabljena pogosteje, kar je smiselno, saj je multiplikativni šum '
        'v temnih predelih skoraj ničen in tam glajenje ni potrebno. Ker so filtri inicializirani naključno, številka filtra '
        'v obeh modelih ne pomeni iste vloge (filter 6 je pri aditivnem korekcijski, pri multiplikativnem identiteta).')

    D.h('6.5 Karte uteži druge veje', 2)
    D.fig(IMG / 'nb_17.jpg', 'Model za aditivni šum: vhod, 8 map uteži (svetlo = velika utež) in izbran filter (argmax) za '
          'vsak piksel.')
    D.bullets([
        'Uteži enostranskih filtrov (0, 2, 4, 5) so ob vsakem robu na eni strani svetle, na drugi temne: mreža izbere filter, '
        'katerega območje leži na **isti strani roba** kot piksel.',
        'Na velikih enobarvnih površinah se mešata filtra 3 in 2 (vijolična in zelena na karti argmax; povprečni uteži 0,21 '
        'in 0,20) – tam je glajenje iz široke okolice najboljše.',
        'Na tankih črtah zvezd prevladuje majhen filter 7 (svetlo modra), ki je skoraj identiteta in črte ne razmaže.',
        'Filter 6 (Σ < 0) je uporabljen skoraj samo znotraj **črne** elipse: tam clip odreže negativen šum in svetlost umetno '
        'dvigne; filter z negativno vsoto to pristranskost verjetno popravi (zniža svetlost nazaj proti 0).',
        'Utež piksla je redko točno 1 za en filter – mreža filtre **meša** in tako dobi zvezne prehode med smermi glajenja.',
    ])

    D.h('6.6 Resnične fotografije', 2)
    D.p('Uporabljene so tri proste testne fotografije iz scikit-image: **mačka** (451 × 300, dlaka in brki – fine teksture), '
        '**astronavtka** (512 × 512, obraz, ostri robovi, zastava, enobarvne površine) in **kava** (600 × 400, gladke '
        'krivulje, odsevi, les). Ker je mreža polno konvolucijska, slik ni treba rezati na 256 × 256. Za realne fotografije '
        'nimamo čiste različice, zato je ocena kvalitativna. Narejena sta dva poskusa: (1) mreža na **originalni** '
        'fotografiji (le malo naravnega šuma in kompresijskih artefaktov) in (2) mreža na fotografiji z **dodanim umetnim '
        'šumom** σ = 0,2, kjer original služi kot referenca in lahko izračunamo PSNR.')
    D.fig(IMG / 'nb_20.jpg', 'Mačka, model za aditivni šum: original, mreža na originalu, zašumljena (σ = 0,2, PSNR '
          '14,4 dB), mreža na zašumljeni (27,5 dB); spodaj povečani izseki (oko, lice, brki).')
    D.bullets([
        '**Na originalu** mreža močno zgladi teksture: dlaka in brki skoraj izginejo, površine postanejo enobarvne ploskve '
        'z ostrimi mejami (učinek „oljne slike“ / risanke).',
        '**Ohranjeni so izraziti robovi:** obris očesa, zenica, odsev v očesu, rob nosu.',
        '**Na zašumljeni sliki** se PSNR izboljša s 14,4 na 27,5 dB; oblika očesa je ohranjena, dlaka in brki so izgubljeni, '
        'na licu ostanejo rahle barvne lise.',
    ])
    D.note('**Zakaj mreža „pobarva“ ploskve?** Mreža je videla le enobarvne like z ostrimi robovi in šum z σ ≥ 0,1. Naučila se je, '
           'da je vse, kar ni oster rob med ploskvama, šum. Fina tekstura (dlaka, les, pena, drobno besedilo) ima amplitudo in '
           'frekvence, podobne šumu, in je manjša od filtra 11 × 11, zato jo mreža odstrani. To ni napaka implementacije, '
           'temveč posledica učnih podatkov (domenski razkorak – domain gap).')
    D.p('**Astronavtka (aditivni model):** koža je zglajena (pege izginejo), oči, obrvi in usta ostanejo ostri; lasje izgubijo '
        'pramene; večje oblike na našitku so ohranjene, drobno besedilo postane neberljivo (črke so manjše od filtra); ravni '
        'robovi rakete so na originalu odlično ohranjeni, na zašumljeni sliki nekoliko nazobčani (15,2 → 26,0 dB). '
        '**Kava:** rob skodelice in krožnika ostane oster (15,2 → 25,6 dB), fine letnice lesa izginejo, drobne pike v peni '
        'so odstranjene, svetli odsevi na žlički in robu tekočine so ohranjeni (majhne strukture z visokim kontrastom mreža '
        'prepozna kot rob, ne kot šum).')
    D.fig(IMG / 'nb_24.jpg', 'Mačka, model za multiplikativni šum (zašumljena 20,4 dB → filtrirana 30,4 dB).')
    D.p('Model za multiplikativni šum na originalu zgladi **manj** (brki deloma ostanejo, dlaka okoli očesa delno ohranjena): '
        'med učenjem je videl šibkejši šum, zlasti v temnih predelih, zato je manj agresiven. Temni predeli (zenica, temne '
        'proge, črna čelada astronavtke, temen les) so pri multiplikativnem šumu skoraj nezašumljeni in jih mreža pusti '
        'skoraj nespremenjene; najbolj očiščeni so svetli predeli (skodelica, ozadje, obraz).')
    D.fig(IMG / 'nb_23.jpg', 'Model za aditivni šum: uteži na originalni fotografiji mačke.')
    D.p('Uteži se na fotografiji obnašajo enako kot na generiranih slikah: enostranski filtri (0, 2, 4, 5) se izmenjujejo ob '
        'robovih, filter 7 (skoraj identiteta) prevladuje na tankih strukturah (brki), filter 3 na gladkih površinah in v zabrisanem ozadju. '
        'Pri modelu za multiplikativni šum na mački prevladuje majhen filter 7, na finih kontrastnih strukturah pa filter 6 '
        '(skoraj identiteta) – zato ta model ohrani več podrobnosti.')

    D.table(['Fotografija', 'Šum', 'σ', 'Zašumljena', 'Bilateralni', 'Mreža'], [
        ['mačka', 'add', '0,1', '20,06', '28,76', '**29,54**'],
        ['mačka', 'add', '0,2', '14,39', '18,71', '**27,51**'],
        ['mačka', 'add', '0,3', '11,58', '13,71', '**25,87**'],
        ['mačka', 'mul', '0,1', '26,33', '**32,32**', '32,09'],
        ['mačka', 'mul', '0,2', '20,36', '28,49', '**30,42**'],
        ['mačka', 'mul', '0,3', '17,00', '22,92', '**29,18**'],
        ['astronavtka', 'add', '0,1', '20,70', '28,13', '**28,33**'],
        ['astronavtka', 'add', '0,2', '15,22', '19,66', '**25,96**'],
        ['astronavtka', 'add', '0,3', '12,28', '14,71', '**23,86**'],
        ['astronavtka', 'mul', '0,1', '25,49', '**32,00**', '31,50'],
        ['astronavtka', 'mul', '0,2', '19,93', '26,41', '**29,74**'],
        ['astronavtka', 'mul', '0,3', '16,82', '21,09', '**28,13**'],
        ['kava', 'add', '0,1', '20,62', '**28,30**', '27,26'],
        ['kava', 'add', '0,2', '15,18', '19,81', '**25,55**'],
        ['kava', 'add', '0,3', '12,26', '14,74', '**23,72**'],
        ['kava', 'mul', '0,1', '26,65', '**31,14**', '29,34'],
        ['kava', 'mul', '0,2', '20,97', '27,56', '**28,21**'],
        ['kava', 'mul', '0,3', '17,77', '22,80', '**27,18**'],
    ], 'PSNR [dB] na fotografijah z umetnim šumom (krepko = boljši od obeh filtrov).', widths=[3, 1.6, 1.4, 3.3, 3.3, 3.3], size=10)
    D.bullets([
        'Pri **aditivnem** šumu σ = 0,2 in 0,3 je mreža na vseh fotografijah izrazito boljša od bilateralnega filtra: '
        '+5,7 do +12,2 dB (največ mačka, σ = 0,3: 25,87 proti 13,71 dB).',
        'Pri **multiplikativnem** šumu σ = 0,3 je prednost mreže 4,4–7,0 dB, pri σ = 0,2 pa le od +0,7 dB (kava) do '
        '+3,3 dB (astronavtka).',
        '**Pri šibkem šumu (σ = 0,1) bilateralni filter pogosto zmaga** (vsi primeri multiplikativnega šuma in kava pri '
        'aditivnem: 28,30 proti 27,26 dB). Razlog: mreža na fotografijah poleg šuma odstrani tudi fine teksture. Pri šibkem '
        'šumu je napaka zaradi izgubljene teksture večja od pridobitve z odstranitvijo šuma. Bilateralni filter s σ_{barva} '
        '= 0,3 pri šibkem šumu gladi zmerno in teksturo z visokim kontrastom pusti. Poleg tega σ = 0,1 je spodnja meja '
        'učnega razpona.',
        'Za boljše delovanje na fotografijah bi morali v učne podatke dodati teksture ali realne slike.',
    ])


def sec_omejitve(D):
    D.h('7 Omejitve in možne izboljšave', 1)
    D.bullets([
        '**Učni podatki brez teksture:** največja omejitev. Izboljšava: dodati naključne teksture (šum Perlin, črte, vzorci), '
        'gradiente svetlosti (sence), zamegljene robove ali kar realne fotografije (npr. nabor DIV2K, BSD) kot čiste slike.',
        '**Fiksen razpon σ ∈ [0,1; 0,3]:** pri šibkejšem šumu (realne fotografije) mreža gladi preveč. Izboljšava: širši razpon '
        '(npr. 0–0,3), ali kot dodaten vhod podati oceno σ (kot pri mreži FFDNet).',
        '**Ločena modela za vsak tip šuma:** model ne ve, kakšen šum ima. Izboljšava: en model, učen na mešanici obeh tipov '
        '(naključna izbira za vsako sliko), morda z več filtri.',
        '**Isti filtri in iste uteži za vse barvne kanale:** v redu, ker je šum v kanalih enak in robovi so na istem mestu, '
        'a mreža ne izkoristi korelacije med kanali (npr. svetlost/barvitost). Izboljšava: filtriranje v prostoru YCbCr ali '
        'filtri z 3 vhodnimi kanali.',
        '**Le 8 filtrov 11 × 11:** omejen nabor smeri; vogali so zaobljeni. Izboljšava: več filtrov (16, 32), različne '
        'velikosti, ali da druga veja napoveduje celotno jedro za vsak piksel (kernel prediction networks).',
        '**Majhna druga veja (receptivno polje 13 × 13):** več blokov ali razširjene (dilated) konvolucije bi dale več konteksta.',
        '**Dolžina učenja:** krivulje še rahlo rastejo – daljše učenje (npr. 300 000 vzorcev) bi prineslo še nekaj desetink dB.',
        '**Šum je neodvisen po pikslih in kanalih:** realni šum kamere je odvisen od signala (Poisson-Gauss), prostorsko '
        'koreliran (demozaičenje) in stisnjen (JPEG). Izboljšava: realističnejši model šuma.',
        '**Funkcija izgube MSE:** daje nekoliko „zmehčane“ rezultate; za vizualno kakovost bi lahko kombinirali MAE ali SSIM '
        'oziroma perceptualno izgubo.',
        '**Sprotno generiranje na CPU:** počasno risanje lahko omejuje hitrost; izboljšava: `DataLoader` z več procesi.',
    ])


QA = [
    ('Zakaj ima prva veja linearno aktivacijo?',
     'Ker naj bo vsak filter klasičen linearni filter – utežena vsota sosednjih pikslov, kot povprečni ali Gaussov filter. '
     'Filtri imajo tudi negativne uteži; ReLU bi negativne izhode odrezal in filtriranje ne bi bilo več konvolucija. '
     'Nelinearnost mreže pride iz druge veje: uteži so nelinearna funkcija slike, zato je celota prostorsko spremenljiv '
     '(adaptiven) linearni filter Σ w_{k}(p)·f_{k}.'),
    ('Zakaj softmax na koncu druge veje?',
     'Da v vsakem pikslu dobimo 8 nenegativnih uteži z vsoto 1 (verjetnosti razredov). Izhod je tako konveksna kombinacija '
     'filtriranih slik in ohrani svetlost, če imajo filtri vsoto ≈ 1. Softmax je odvedljiva, „mehka“ različica izbire '
     'enega filtra (argmax ni odvedljiv), zato se mreža lahko uči z gradientnim spustom.'),
    ('Kaj bi se zgodilo brez residual povezave?',
     'Mreža bi se še vedno učila (le 6 konvolucij), a počasneje in manj stabilno. Residual povezava doda k odvodu člen 1, '
     'zato gradient teče neposredno do zgodnjih slojev (ne izginja), blok pa se uči le popravek F(x). Pri globljih mrežah '
     'brez skip povezav pride do izginjajočega gradienta in degradacije (globlja mreža je slabša od plitve).'),
    ('Zakaj je v prvem ResNet bloku v skip povezavi konvolucija 1 × 1?',
     'Ker ima vhod 3 kanale, izhod pa 32 – za seštevanje morata imeti enako obliko. Konvolucija 1 × 1 vsak piksel posebej '
     'linearno preslika 3 kanale v 32 (128 parametrov). Pri ostalih blokih je skip identiteta.'),
    ('Zakaj clip na [0, 1] in kakšne so posledice?',
     'Vrednosti zunaj [0, 1] niso veljavne svetlosti (tudi senzor saturira), navodila pa zahtevajo „smiselne“ vrednosti. '
     'Posledica je pristranskost: v temnih predelih clip odreže le negativen šum, zato se povprečje zviša (v svetlih zniža), '
     'in manjša napaka ob robovih intervala. Mreža to popravi (npr. filter 6 z negativno vsoto v črni elipsi).'),
    ('Kakšna je razlika med SNR in PSNR?',
     'SNR = 10 log_{10}(Σx^{2}/Σ(x−x̂)^{2}) primerja napako z energijo signala in je odvisen od svetlosti slike. '
     'PSNR = 10 log_{10}(MAX^{2}/MSE) primerja napako z največjo možno vrednostjo (MAX = 1) in je neodvisen od vsebine. '
     'Razlika je 10 log_{10} povprečja x^{2}.'),
    ('Zakaj je SNR v rezultatih ≈ 5 dB nižji od PSNR?',
     'Ker je povprečna energija slike (1/N)Σx^{2} ≈ 0,3, kar je 10 log_{10}(0,3) ≈ −5,2 dB. Razlika je za vsako sliko '
     'drugačna, zato ima pri aditivnem šumu SNR večji raztros kot PSNR. Pri multiplikativnem šumu je obratno: napaka je '
     'sorazmerna svetlosti, zato je SNR stabilnejši.'),
    ('Kaj pomeni izboljšanje za +14,6 dB?',
     'Razmerje MSE je 10^{14,6/10} ≈ 29: srednja kvadratna napaka je 29-krat manjša, RMS napaka ≈ 5,4-krat manjša. '
     'Pravilo: +3 dB ≈ pol manjši MSE, +10 dB = 10-krat manjši MSE.'),
    ('Zakaj filtri 11 × 11?',
     'Tako zahtevajo navodila, smiselno pa je tudi zato, ker je šum močan (σ do 0,3): povprečenje N pikslov zmanjša std za '
     '√N, pri 121 pikslih do 11-krat. Velik filter ima tudi dovolj prostora za enostranske in usmerjene oblike. Slabost: '
     'zaobljeni vogali in več računanja.'),
    ('Koliko parametrov ima mreža?',
     '48 880: prva veja 968 (8 · 11 · 11, brez bias), druga veja 47 912 (prvi blok 10 400, drugi in tretji po 18 624, '
     'klasifikator 264).'),
    ('Zakaj podatke generirate sproti in ne vnaprej?',
     'Vsak korak dobi nove slike, zato je učna množica praktično neskončna, ni prekomernega prileganja in ne potrebujemo '
     'shranjevanja na disk ali epoh. Za spremljanje uporabimo fiksno validacijsko množico, za oceno pa 1000 novih slik.'),
    ('Zakaj reflect padding?',
     'Da izhod ostane enako velik (padding 5 pri jedru 11) in da na robu slike ne nastane temen okvir. Pri zero paddingu bi '
     'filter ob robu povprečil tudi dodane ničle (črno). Zrcaljenje doda vrednosti, podobne vsebini.'),
    ('Zakaj je multiplikativni šum šibkejši v temnih predelih?',
     'Ker je y − x = x(n − 1), torej std napake = σ·x. Pri x ≈ 0 je napaka ≈ 0 – črna ostane črna. Zato je pri istem σ '
     'zašumljena slika za ~5 dB boljša kot pri aditivnem šumu.'),
    ('Zakaj mreža na fotografijah „pobarva“ ploskve (oljna slika)?',
     'Učne slike so imele le enobarvne ploskve in ostre robove, šum pa σ ≥ 0,1. Mreža vse, kar ni oster rob, obravnava kot '
     'šum; fina tekstura (dlaka, les, besedilo) je po amplitudi in frekvencah podobna šumu in manjša od filtra, zato jo '
     'zgladi. To je domenski razkorak med učnimi in realnimi podatki.'),
    ('Kako bi naredili eno mrežo za oba tipa šuma?',
     'Učili bi jo na mešanici: za vsako sliko naključno izberemo aditivni ali multiplikativni šum (in σ). Lahko dodamo še '
     'več filtrov ali vhodni kanal z oceno tipa/moči šuma. Navzkrižni test kaže, da že model za aditivni šum dobro deluje '
     'na multiplikativnem (33,1 dB).'),
    ('Zakaj so isti filtri za vse tri barvne kanale?',
     'Navodila zahtevajo, da vsak kanal ločeno filtriramo z 8 filtri; uporaba istih filtrov (deljenje uteži) je smiselna, '
     'ker je šum v vseh kanalih enako porazdeljen in robovi so na istih mestih. Tudi uteži druge veje so skupne vsem kanalom, '
     'zato se vsi kanali gladijo enako in ne nastanejo barvni zamiki ob robovih. Manj parametrov.'),
    ('Kako je to implementirano (trik z reshape)?',
     '(B, 3, H, W) → reshape (B·3, 1, H, W) → Conv2d(1, 8, 11) → (B·3, 8, H, W) → reshape (B, 3, 8, H, W). Vsak kanal je '
     'obravnavan kot ločena enokanalna slika v paketu – en klic konvolucije brez zanke.'),
    ('Kaj dela BatchNorm v eval načinu?',
     'Ne računa statistik paketa, temveč uporabi shranjeno drseče povprečje in varianco iz učenja (ter naučena γ, β). Izhod '
     'je tako odvisen le od ene slike. Zato pred testiranjem kličemo model.eval(); pozabljen eval bi dal drugačne rezultate.'),
    ('Kakšna je razlika med Adam in AdamW?',
     'Oba prilagajata korak vsakega parametra z momentoma gradienta. AdamW slabljenje uteži (weight decay) izvede ločeno, '
     'neposredno na utežeh, Adam pa ga (kot L2) doda gradientu, kjer ga normalizacija z √v pokvari. V poskusih enako '
     '(29,03 dB): privzeti weight_decay 0,01 pri lr = 1e-3 pomeni zelo majhno slabljenje na korak, regularizacija pa pri '
     'neskončnih podatkih ni potrebna.'),
    ('Zakaj MSE in ne MAE?',
     'PSNR je izračunan iz MSE, zato z MSE optimiziramo prav to metriko; pri Gaussovem šumu je MSE tudi statistično optimalna '
     '(največje verjetje). MAE je v poskusu dala 0,8 dB manj; je robustnejša na osamelce in včasih ohrani ostrejše robove. '
     'RMSE ima isti minimum kot MSE (koren je monoton) in je dala skoraj enako (28,94 dB), ker Adam razliko v skali '
     'gradienta izravna.'),
    ('Zakaj je bil Dropout slabši od BatchNorm?',
     'Dropout je regularizacija proti prekomernemu prileganju, ki ga pri sprotnih podatkih ni. Naključno izklapljanje kanalov '
     'vnaša šum v napoved uteži, kar učenje upočasni (27,4 dB). BatchNorm pa normalizira aktivacije in stabilizira učenje.'),
    ('Kakšno je receptivno polje druge veje?',
     '13 × 13 pikslov (6 konvolucij 3 × 3: 1 + 6 · 2), konvolucije 1 × 1 ga ne povečajo. To je približno toliko kot filter '
     '11 × 11, zato druga veja vidi, ali je v območju filtra rob in na kateri strani.'),
    ('Kaj so enostranski filtri in kako ohranjajo robove?',
     'Filtri, ki povprečujejo le piksle na eni strani središča (levo, desno, zgoraj, spodaj, diagonalno). Ob robu druga veja '
     'izbere filter, ki leži na isti strani roba kot piksel, zato se barvi z obeh strani ne zmešata. Enako kot Kuwahara '
     'filter, ki izbere podokno z najmanjšo varianco.'),
    ('Zakaj imajo nekateri filtri negativne dele?',
     'Pri enostranskih filtrih (0, 2) je to kombinacija glajenja in odvoda: pozitivni del gladi, negativni na nasprotni strani '
     'pa poveča kontrast roba (izostritev); spekter ima dva ločena vrha. Filter 3 (aditivni) ima negativno središče (−0,06): '
     'povpreči široko okolico in skoraj izpusti zašumljen središčni piksel. Majhni centrirani filtri (7 pri aditivnem, 6 in 7 '
     'pri multiplikativnem) imajo pozitivno središče in rahlo negativno okolico – identiteta z rahlo izostritvijo.'),
    ('Kaj pokaže FFT spekter filtra?',
     'Katere prostorske frekvence in v katerih smereh filter prepušča. Svetla pika v središču = nizkoprepustni (gladilni) '
     'filter; podolgovat ali razcepljen spekter = usmerjen filter; obroč = srednje frekvence ojača bolj kot DC (rahla '
     'izostritev). Vsak prikaz je normiran posebej. Zamik filtra spremeni le fazo, ne |FFT| – enostranskost vidimo na utežeh.'),
    ('Zakaj so uteži filtrov inicializirane okoli 1/121?',
     'Da je vsak filter na začetku približno povprečni filter z vsoto ≈ 1 – izhod ima takoj pravo svetlost in učenje začne iz '
     'smiselne točke. Dodan šum (std 0,01) poskrbi, da se filtri razlikujejo in se specializirajo.'),
    ('Zakaj prva veja nima bias?',
     'Bias bi vsem pikslom prištel konstanto, kar ni lastnost filtra glajenja; filter naj bo čista utežena vsota pikslov.'),
    ('Zakaj kosinusno zmanjševanje stopnje učenja?',
     'Na začetku veliki koraki za hiter napredek, na koncu majhni, da se uteži umirijo v minimumu in validacijski PSNR ne niha. '
     'lr pada od 1e-3 do 5e-5 v 6250 korakih.'),
    ('Kolikšen je bil batch in koliko korakov?',
     '16 slik na korak; 100 000 vzorcev = 6250 korakov za vsak končni model; poskusi 16 000 vzorcev = 1000 korakov.'),
    ('Kako mreža deluje na slikah druge velikosti?',
     'Je polno konvolucijska (samo konvolucije s paddingom, brez polno povezanih slojev in brez zmanjševanja), zato deluje na '
     'poljubni velikosti in izhod je enako velik kot vhod (preverjeno na 101 × 77 in na fotografijah).'),
    ('Zakaj risanje z anti-aliasingom in shift=4?',
     'Anti-aliasing da robovom vmesne vrednosti (delna pokritost piksla), kot pri fotografiji; brez njega bi bili robovi '
     'stopničasti in mreža bi se učila nerealnih robov. shift=4 omogoča koordinate z natančnostjo 1/16 piksla.'),
    ('Zakaj urejate točke poligona po kotu?',
     'Da je poligon enostaven (stranice se ne sekajo). Pri štirikotniku bi naključni vrstni red lahko dal „metuljček“.'),
    ('Zakaj je bilateralni filter na fotografijah pri σ = 0,1 boljši od mreže?',
     'Mreža poleg šuma odstrani tudi fine teksture, ker jih v učenju ni videla; pri šibkem šumu izguba teksture stane več, '
     'kot pridobimo z odstranitvijo šuma. Bilateralni filter teksture z visokim kontrastom pusti. Pri σ = 0,1 je bilateralni '
     'enakovreden ali boljši pri multiplikativnem šumu na vseh treh fotografijah in pri aditivnem na kavi. Pri aditivnem '
     'šumu σ = 0,2–0,3 je mreža boljša za 5,7–12,2 dB, pri multiplikativnem σ = 0,3 za 4,4–7,0 dB.'),
    ('Zakaj je bilateralni filter na generiranih slikah pri aditivnem šumu slab?',
     'Ker ima fiksen σ_{barva} = 0,3: pri močnem šumu so razlike zaradi šuma primerljive z razlikami na robovih, zato filter '
     'šum obravnava kot robove in ga ne odstrani (20,7 dB, velik raztros). Mreža pa se prilagodi vsakemu pikslu.'),
    ('Ali je ovrednotenje pošteno (ali je mreža testne slike videla)?',
     'Da, pošteno: testne slike so generirane s semenom 2024 (učenje 0/1, validacija 12345), zato so nove. Klasični filtri so '
     'ocenjeni na istih slikah z istim šumom.'),
    ('Ali mreža pozna σ šuma?',
     'Ne. σ je za vsako sliko naključen v [0,1; 0,3] in ni podan kot vhod; mreža ga mora oceniti sama iz slike – slepo '
     'odstranjevanje šuma v tem razponu.'),
    ('Zakaj je izboljšanje večje pri močnejšem šumu?',
     'Pri močnem šumu je začetna napaka velika in je veliko prostora za izboljšanje; pri šibkem šumu je napaka zašumljene '
     'slike že majhna, mreža pa z glajenjem vnese nekaj lastne napake (zaobljeni vogali, lise).'),
    ('Zakaj je model za multiplikativni šum slabši na aditivnem šumu?',
     'Med učenjem je videl šibkejši šum in skoraj nič šuma v temnih predelih, zato je manj agresiven in temnih predelov ne '
     'zgladi dovolj (27,2 dB proti 29,8 dB namenskega modela).'),
    ('Kaj naredi torch.no_grad() in zakaj model.eval()?',
     'no_grad izklopi beleženje operacij za vzvratno razširjanje – hitreje in manj pomnilnika pri testiranju. eval() preklopi '
     'BatchNorm na shranjene statistike (in izklopi Dropout).'),
    ('Kaj je razlika med konvolucijo in korelacijo?',
     'Konvolucija jedro zrcali, korelacija ne. PyTorch Conv2d računa korelacijo; za naučene filtre je vseeno, pri prikazu pa '
     'utež desno od središča pomeni piksel desno od trenutnega.'),
]


def sec_vprasanja(D):
    D.h('8 Možna vprašanja na zagovoru z odgovori', 1)
    D.p(f'Spodaj je {len(QA)} vprašanj, ki se lahko pojavijo na zagovoru, s kratkimi odgovori. Odgovore je dobro znati '
        'povedati s svojimi besedami in jih podkrepiti s številkami iz rezultatov.')
    for i, (q, a) in enumerate(QA, 1):
        par = D.d.add_paragraph()
        par.paragraph_format.keep_with_next = True
        par.paragraph_format.space_after = Pt(2)
        D._inline(par, f'**{i}. {q}**')
        D.p(a)


GLOSSARY = [
    ('aditivni šum', 'additive noise'), ('multiplikativni (pegast) šum', 'multiplicative (speckle) noise'),
    ('glajenje z ohranjanjem robov', 'edge-preserving smoothing'), ('jedro, filter', 'kernel, filter'),
    ('konvolucija / korelacija', 'convolution / cross-correlation'), ('razširitev robov', 'padding'),
    ('zrcaljenje', 'reflect padding'), ('receptivno polje', 'receptive field'),
    ('prenosna (aktivacijska) funkcija', 'activation function'), ('linearna aktivacija', 'linear (identity) activation'),
    ('preostala (residual) povezava', 'residual / skip connection'), ('paketna normalizacija', 'batch normalization'),
    ('izpuščanje', 'dropout'), ('paket', 'batch'), ('korak učenja', 'training step / iteration'),
    ('stopnja učenja', 'learning rate'), ('kosinusno zmanjševanje', 'cosine annealing'),
    ('slabljenje uteži', 'weight decay'), ('vzvratno razširjanje', 'backpropagation'),
    ('gradientni spust', 'gradient descent'), ('funkcija izgube', 'loss function'),
    ('srednja kvadratna napaka', 'mean squared error (MSE)'), ('srednja absolutna napaka', 'mean absolute error (MAE)'),
    ('razmerje signal/šum', 'signal-to-noise ratio (SNR)'), ('vršno razmerje signal/šum', 'peak signal-to-noise ratio (PSNR)'),
    ('prekomerno prileganje', 'overfitting'), ('validacijska množica', 'validation set'),
    ('omejitev vrednosti', 'clipping / clamping'), ('pristranskost', 'bias'),
    ('glajenje robov risanja', 'anti-aliasing'), ('polno konvolucijska mreža', 'fully convolutional network'),
    ('deljenje uteži', 'weight sharing'), ('razširjanje dimenzij', 'broadcasting'),
    ('amplitudni spekter', 'magnitude spectrum (|FFT|)'), ('domenski razkorak', 'domain gap'),
    ('bilateralni filter', 'bilateral filter'), ('anizotropna difuzija', 'anisotropic diffusion'),
    ('medianin filter', 'median filter'), ('tenzor', 'tensor'), ('grafična procesna enota', 'GPU'),
]


def sec_slovar(D):
    D.h('9 Slovarček pojmov', 1)
    D.table(['Slovensko', 'Angleško'], [[a, b] for a, b in GLOSSARY], 'Slovarček pojmov (SLO – ENG).', widths=[8, 8])


def footer_page_numbers(D):
    sec = D.d.sections[0]
    sec.different_first_page_header_footer = True
    par = sec.footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(par, 'PAGE', '1')
    for r in par.runs:
        set_run_font(r._r, BODY_FONT)
        r.font.size = Pt(11)


def build():
    extract_notebook_images()
    draw_architecture()
    draw_lr_schedule()
    D = Doc()
    title_page(D)
    toc(D)
    sec_uvod(D)
    sec_orodja(D)
    sec_teorija(D)
    sec_impl(D)
    sec_ucenje(D)
    sec_rezultati(D)
    sec_omejitve(D)
    sec_vprasanja(D)
    sec_slovar(D)
    footer_page_numbers(D)
    D.save(OUT)
    print('Shranjeno:', OUT, '| slik:', D.fig_n, '| tabel:', D.tab_n)
    fill_toc_with_word(OUT)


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


if __name__ == '__main__':
    build()
