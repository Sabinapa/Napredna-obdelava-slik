"""Preprosto gradivo za zagovor (brez predznanja) – Vaja 1: Odstranjevanje šuma.

Zagon:  python zagovor/make_docx_preprosto.py
Uporabi pomožne razrede iz make_docx.py in slike v zagovor/slike/ (najprej mora
enkrat teči make_docx.py, ki slike izvozi iz zvezka).
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

import make_docx as M

OUT = M.HERE / 'Zagovor_preprosto.docx'
IMG = M.IMG


# ======================================================================================
# Dodatne preproste slike
# ======================================================================================
def draw_edge_example():
    """1D primer: stopnica (rob) s šumom, navadno povprečje proti povprečju z ene strani."""
    rng = np.random.default_rng(3)
    x = np.arange(60)
    clean = np.where(x < 30, 0.25, 0.75)
    noisy = clean + rng.normal(0, 0.08, x.size)
    k = 7
    pad = np.pad(noisy, k, mode='edge')
    mean = np.array([pad[i:i + 2 * k + 1].mean() for i in range(x.size)])
    # povprečje samo z "mirnejše" strani (manjša razpršenost) – ideja ohranjanja robov
    left = np.array([pad[i:i + k + 1] for i in range(x.size)])
    right = np.array([pad[i + k:i + 2 * k + 1] for i in range(x.size)])
    edge = np.where(left.std(1) < right.std(1), left.mean(1), right.mean(1))

    fig, ax = plt.subplots(1, 3, figsize=[13, 3.3], sharey=True)
    for a, y, t in zip(ax, [noisy, mean, edge],
                       ['zašumljen signal', 'navadno povprečje sosedov\n(rob se zabriše)',
                        'povprečje samo z ene strani roba\n(rob ostane oster)']):
        a.plot(x, clean, 'k--', lw=1, label='čisti signal')
        a.plot(x, y, 'o-', ms=3, lw=1.2, color='tab:blue' if a is ax[0] else 'tab:orange')
        a.set_title(t, fontsize=11); a.set_xlabel('položaj piksla'); a.grid(alpha=.3)
    ax[0].set_ylabel('svetlost'); ax[0].legend(loc='upper left', fontsize=9)
    plt.tight_layout()
    path = IMG / 'preprosto_rob.png'
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


def draw_softmax_example():
    """Softmax: 8 števil -> 8 deležev, ki se seštejejo v 100 %."""
    z = np.array([2.0, 0.5, 1.0, 3.0, -1.0, 0.0, 0.5, 1.5])
    p = np.exp(z) / np.exp(z).sum()
    fig, ax = plt.subplots(1, 2, figsize=[11, 3])
    ax[0].bar(range(8), z, color='tab:gray'); ax[0].set_title('surove ocene druge veje (poljubna števila)')
    ax[1].bar(range(8), p * 100, color='tab:green'); ax[1].set_title('po softmax: deleži v %, vsota = 100 %')
    for i, v in enumerate(p * 100):
        ax[1].text(i, v + 1, f'{v:.0f}%', ha='center', fontsize=9)
    for a in ax:
        a.set_xticks(range(8)); a.set_xlabel('filter'); a.grid(alpha=.3, axis='y')
    plt.tight_layout()
    path = IMG / 'preprosto_softmax.png'
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


def keep_tables_together(D):
    """Vse vrstice vsake tabele (razen zadnje) vežemo na naslednjo, da se tabela ne razlomi."""
    for t in D.d.tables:
        for row in t.rows[:-1]:
            for cell in row.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.keep_with_next = True


def toc_short(D):
    """Kazalo samo s poglavji (1. raven), da je na eni strani."""
    par = D.d.add_paragraph()
    r = par.add_run('Kazalo'); r.bold = True; r.font.size = Pt(16)
    M.set_run_font(r._r, M.BODY_FONT)
    M.add_field(D.d.add_paragraph(), r'TOC \o "1-1" \h \z \u',
                'Desni klik → Posodobi polje → Posodobi celotno tabelo.')


def rfig(D, path, caption, where, look=None, width=15):
    """Slika z oznako, kje v poročilu (porocilo.ipynb / .html) jo najdeš, in kaj na njej pogledati."""
    loc = 'ni v poročilu – dodatna razlaga' if where is None else f'v poročilu: {where}'
    D.fig(path, f'{caption} [{loc}]', width)
    if look:
        par = D.d.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.LEFT
        par.paragraph_format.left_indent = M.Cm(0.5)
        D._inline(par, f'**Na sliki poglej:** {look}')


def crop(src, dst, top, bottom):
    """Izreže vodoravni pas slike (deleža višine od top do bottom)."""
    im = Image.open(IMG / src)
    w, h = im.size
    im.crop((0, int(top * h), w, int(bottom * h))).save(IMG / dst, quality=92)
    return IMG / dst


# ======================================================================================
# Vsebina
# ======================================================================================
# ======================================================================================
# Okvirčki: kaj zahtevajo navodila + vprašanja "Kaj pa če …?"
# ======================================================================================
NAVODILA = {
    'gen': [
        ('Prazna slika, pobarvana z naključno barvo', 'da – ozadje vsake slike je naključne barve', 'pogl. 1, vse slike'),
        ('Velikost 256 × 256 pikslov', 'da – izpis „oblika: (256, 256, 3)“', 'pogl. 1, pod „Učni primerki“'),
        ('Trikotniki in štirikotniki iz 3 ali 4 naključnih točk (poligon)', 'da – fillPoly', 'pogl. 1, koda draw_polygon'),
        ('Elipsa: naključno središče, kot rotacije, dva polmera', 'da – ellipse', 'pogl. 1, koda draw_ellipse'),
        ('Zvezda: središče in 4 ali 5 krakov, vsak povezan s središčem', 'da – line', 'pogl. 1, koda draw_star'),
        ('Vsak lik z drugo naključno barvo', 'da – random_color za vsak lik', 'pogl. 1, slike'),
        ('Risanje z anti-aliasingom (npr. OpenCV fillPoly, ellipse, line)', 'da – cv2.LINE_AA', 'pogl. 1, povečava roba'),
        ('Za učenje 5 primerkov vsake vrste lika na sliko', 'da – generate_image(…, 5, 5, 5, 5)', 'pogl. 1, „Učni primerki“'),
        ('V poročilu primeri, kjer so prikazani vsi liki', 'da – 8 učnih slik', 'pogl. 1, „Učni primerki“'),
    ],
    'sum': [
        ('Aditivni šum: normalna porazdelitev, povprečje 0', 'da – rng.normal(0, σ), prištejemo', 'pogl. 2, koda noise_add'),
        ('Multiplikativni šum: normalna porazdelitev, povprečje 1', 'da – rng.normal(1, σ), pomnožimo', 'pogl. 2, koda noise_mul'),
        ('σ naključno med 0,1 in 0,3 za vsako sliko', 'da – random_sigma()', 'pogl. 2, izpis „σ: min=… max=…“'),
        ('Pred mrežo preveriti, da so vrednosti smiselne', 'da – clip na [0, 1]', 'pogl. 2, izpis min/max'),
    ],
    'mreza': [
        ('Arhitektura po zgledu filtriranja z ohranjanjem robov, dve veji', 'da – veja filtrov + veja uteži', 'pogl. 3, besedilo in koda'),
        ('Prva veja: razreže sliko na R, G, B', 'da – reshape v filter_branch', 'pogl. 3, koda EPSFilterNet'),
        ('Vsak kanal ločeno z 8 konv. filtri 11 × 11', 'da – Conv2d(1, 8, 11)', 'pogl. 3, izpis modela'),
        ('Linearna prenosna funkcija', 'da – brez aktivacije za filter_0', 'pogl. 3, koda'),
        ('Ne pokvari velikosti slike', 'da – padding 5; preverjeno tudi za 101 × 77', 'pogl. 3, izpis „vhod … -> izhod …“'),
        ('Druga veja: trije ResNet bloki, 32 kanalov, 3 × 3', 'da', 'pogl. 3, izpis modela (ResNetBlock 0, 1, 2)'),
        ('Dropout ali BatchNorm, ReLU, residual povezava', 'da – BatchNorm (Dropout preizkušen)', 'pogl. 3, koda ResNetBlock'),
        ('Konvolucija 32 → 8 razredov, softmax nad 8 kanali', 'da – classifier 1 × 1 + Softmax(dim=1)', 'pogl. 3, izpis „vsota uteži: 1.0000“'),
        ('Združitev: izhode prve veje pomnoži z drugo vejo, seštej, konkateniraj v RGB', 'da – vrstica out = …sum(dim=2)', 'pogl. 3, koda forward'),
    ],
    'ucenje': [
        ('Funkcija izgube MSE, RMSE ali MAE', 'da – vse tri preizkušene, izbrana MSE', 'pogl. 4.1, tabela'),
        ('Adam / AdamW, lr okoli 1e-3', 'da – oba preizkušena, izbran Adam, lr = 1e-3', 'pogl. 4.1 in 4.2'),
        ('Dobri rezultati po okoli 100 000 korakih/vzorcih', 'da – 100 000 vzorcev na model', 'pogl. 4.2, izpis konfiguracije'),
    ],
    'ocena': [
        ('Metriki SNR in PSNR', 'da – funkciji snr in psnr', 'pogl. 5, koda in formuli'),
        ('Kvaliteta na 1000 generiranih slikah', 'da – za oba tipa šuma', 'pogl. 5.1 in 5.2, tabeli'),
    ],
    'filtri': [
        ('Pokažite nabor naučenih filtrov, ločeno za aditivni in multiplikativni šum', 'da', 'pogl. 6.1 in 6.2'),
    ],
    'foto': [
        ('Kvaliteta na nekaj izbranih realnih fotografijah (kvalitativno)', 'da – 3 fotografije, oba modela', 'pogl. 7'),
        ('Prikažite slike in izpostavite ohranjene/odstranjene podrobnosti', 'da – povečani izseki in komentarji', 'pogl. 7.1 in 7.2'),
    ],
    'oddaja': [
        ('Poročilo in program v Jupyter Notebook (.ipynb)', 'da – porocilo.ipynb', 'mapa naloge'),
        ('Zaledne funkcije lahko v ločenih .py datotekah', 'da – 4 datoteke .py', 'mapa naloge'),
        ('naloga.zip: porocilo.ipynb + .html izvoz + lastne .py datoteke, nič drugega', 'da – 6 datotek', 'oddaja/naloga.zip'),
        ('V celicah odgovori, grafi, slike in komentirana koda', 'da – komentar pod vsakim rezultatom', 'celo poročilo'),
    ],
}

KAJCE = {
    'gen': [
        ('Kaj pa če bi risala brez anti-aliasinga?',
         'Robovi bi bili stopničasti. Mreža bi se naučila takih robov in bi na pravih fotografijah, kjer so robovi mehki, delovala slabše.'),
        ('Kaj pa če bi imela na slikah samo trikotnike?',
         'Mreža bi videla le ravne robove. Ne bi se naučila ohranjati krivulj (elipse) in tankih črt (zvezde), zato bi jih zabrisala.'),
        ('Kaj pa če bi za učenje vzela prave fotografije?',
         'Zanje nimamo čiste različice. Lahko bi vzeli zelo kakovostne fotografije kot „čiste“ in jim sami dodali šum – mreža bi se tako naučila tudi tekstur (dlaka, les).'),
    ],
    'sum': [
        ('Kaj pa če ne bi naredila clipa?',
         'V sliki bi bile vrednosti pod 0 in nad 1, ki jih na pravi sliki ni. Mreža bi se učila na nerealnih podatkih, prikaz slike pa bi bil napačen.'),
        ('Kaj pa če bi učila samo s σ = 0,1?',
         'Mreža bi dobro odstranila šibek šum, pri močnem (σ = 0,3) pa bi pustila veliko šuma, ker ga ni nikoli videla.'),
        ('Kaj pa če dam mreži šum s σ = 0,5 (močnejši od učnega)?',
         'Še vedno ga bo zmanjšala, a slabše, saj tako močnega šuma ni videla. Mreža dobro dela v območju, v katerem se je učila.'),
    ],
    'mreza': [
        ('Kaj pa če bi bili filtri 3 × 3 namesto 11 × 11?',
         'Filter bi povprečil le 9 pikslov namesto 121. Pri močnem šumu to ni dovolj za lepo glajenje, slika bi ostala bolj zrnata. Prednost: hitreje in manj uteži.'),
        ('Kaj pa če bi imela 16 filtrov namesto 8?',
         'Več smeri in oblik glajenja – morda malo boljši rezultat, a več uteži in počasneje. Že pri 8 sta dva filtra redko uporabljena, zato velikega izboljšanja ne bi pričakovala.'),
        ('Kaj pa če odstranim softmax?',
         'Uteži bi bile lahko negativne in se ne bi seštele v 1. Svetlost slike bi se lahko spreminjala, učenje bi bilo manj stabilno, rezultat ne bi bil več „mešanica“ filtrov.'),
        ('Kaj pa če odstranim residual povezave?',
         'Pri samo treh blokih bi mreža še delovala, a bi se učila počasneje. Pri globokih mrežah (deset in več blokov) je brez njih učenje zelo težko.'),
        ('Kaj pa če bi v prvi veji dodala ReLU (nelinearnost)?',
         'Filtri ne bi bili več pravi linearni filtri – ne bi jih mogli prikazati in razložiti kot glajenje, negativni deli bi se izgubili.'),
        ('Kaj pa če ne bi uporabila paddinga?',
         'Filter 11 × 11 bi sliko na vsaki strani skrajšal za 5 pikslov: iz 256 × 256 bi dobili 246 × 246, kar se ne bi ujemalo z originalom.'),
        ('Kaj pa če bi imel vsak barvni kanal svojih 8 filtrov?',
         'To bi bilo 24 filtrov in 3-krat več uteži v prvi veji. Ker je šum v vseh kanalih enak, to ni potrebno; tudi profesorjev primer uporablja skupne filtre.'),
        ('Kaj pa če dam mreži črno-belo sliko?',
         'Mreža pričakuje 3 kanale, zato sivo sliko trikrat ponovimo (R = G = B). Velikost slike pa je lahko poljubna, ker so v mreži samo konvolucije.'),
    ],
    'ucenje': [
        ('Kaj pa če bi učila samo 1000 korakov?',
         'Na grafu učenja se vidi, da kakovost na začetku hitro raste: že pri ~16 000 slikah je PSNR okoli 29 dB, pri 100 000 pa 30,2 dB. Rezultat bi bil malo slabši.'),
        ('Kaj pa če bi uporabila vedno istih 1000 slik?',
         'Mreža bi se jih lahko naučila „na pamet“ (prekomerno prileganje) in bi bila slabša na novih slikah. Zato generiramo vsakič nove.'),
        ('Kaj pa če bi bila stopnja učenja 0,1?',
         'Koraki bi bili preveliki, napaka bi skakala ali celo naraščala – mreža se ne bi naučila. Že pri 0,003 je bilo učenje nestabilno.'),
        ('Kaj pa če bi učila na procesorju (brez grafične kartice)?',
         'Deluje enako, le precej počasneje – namesto okoli 19 minut bi trajalo več ur.'),
    ],
    'ocena': [
        ('Kaj pa če bi ocenjevala na učnih slikah?',
         'Ocena bi bila prelepa, saj je mreža te slike že videla. Zato testne slike generiramo z drugim semenom (drugačne naključne slike).'),
        ('Kaj pa če model za aditivni šum uporabim na multiplikativnem šumu?',
         'Še vedno deluje (33,1 dB), a slabše od namenskega modela (34,6 dB). To je navzkrižni test v poglavju 5.2.'),
    ],
    'filtri': [
        ('Kaj pa če mrežo naučim še enkrat – dobim iste filtre?',
         'Ne točno istih: začetne uteži so naključne, zato bi bili filtri v drugem vrstnem redu in malo drugačni. Bi pa spet dobila podobne vrste – enostranske, široke in skoraj identiteto.'),
    ],
    'foto': [
        ('Kaj pa če mrežo uporabim na fotografiji brez šuma?',
         'To je stolpec „mreža na originalu“: mreža vseeno gladi in odstrani teksture, ker misli, da so šum.'),
        ('Kaj pa če je fotografija zelo velika (npr. 4000 × 3000)?',
         'Mreža deluje na poljubni velikosti, potrebuje le več pomnilnika in časa. Po potrebi bi sliko obdelali po kosih.'),
    ],
}


def navodila(D, key):
    """Tabela: zahteva iz navodil → ali je izpolnjena → kje v poročilu."""
    rows = [[z, 'Izpolnjeno: ' + i, k] for z, i, k in NAVODILA[key]]
    D.table(['Kaj zahtevajo navodila', 'Kako je narejeno', 'Kje v poročilu'], rows,
            'Kontrolni seznam: zahteve iz navodil za ta korak.', widths=[6.5, 5, 4.5], size=10)


def kajce(D, key):
    """Okvirček z vprašanji „Kaj pa če …?“ in kratkimi odgovori."""
    par = D.d.add_paragraph()
    par.paragraph_format.keep_with_next = True
    par.paragraph_format.space_before = Pt(6)
    D._inline(par, '**Kaj pa če …? (vprašanja, s katerimi profesor preveri razumevanje)**')
    for q, a in KAJCE[key]:
        D.note(f'**{q}** {a}')


KODA_REF = {
    'gen': '1 „Generiranje slik – generate_image.py“',
    'sum': '2 „Dodajanje šuma – generate_noise.py“',
    'mreza': '3 „Nevronska mreža – neural_network.py“',
    'ucenje': '4 „Učenje – nn_train in train.py“',
    'ocena': '5 „Ocenjevanje – snr, psnr, nn_eval“',
    'filtri': '6 „Celice poročila – filtri, uteži, fotografije“',
    'foto': '6 „Celice poročila – filtri, uteži, fotografije“ in 7 „Predstavitev v živo“ (lastna fotografija)',
}


def koda_ref(D, key):
    par = D.d.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.LEFT
    D._inline(par, f'**Koda za ta korak:** dokument Zagovor_koda.docx, poglavje {KODA_REF[key]}.')


PRIMER = {
    'gen': ('imena datoteke in funkcije (`generate_image.py`, `generate_image(256, 256, trikotniki, štirikotniki, elipse, zvezde)`) '
            'ter prikaz v poročilu: vrstica slik za vsak lik posebej in „Učni primerki“ s po 5 liki vsake vrste.',
            'risanje likov (urejanje točk po kotu, zvezde s 4–5 kraki, podpikselsko risanje) in povečava anti-aliasinga.'),
    'sum': ('imeni funkcij `noise_add` in `noise_mul` (`generate_noise.py`) ter prikaz šuma pri treh močeh.',
            'primer kaže σ = 0,1, 0,3, 0,5; mi smo prikazali 0,1, 0,2, 0,3 (znotraj območja iz navodil) in dodali graf napake glede na svetlost.'),
    'mreza': ('seznam slojev mreže (Conv2d(1, 8, 11), ResNetBlock s Conv–BN–ReLU–Conv–BN–Identity–ReLU, Conv2d(32, 8, 1), Softmax), '
              'ime razreda `EPSFilterNet(n_filts=8, resnet_filters=[32, 32, 32])`, ime prve veje `filter_0` (isti filtri za vse kanale) '
              'in to, da mreža vrne dva izhoda (sliko in uteži), izpis s `torchinfo.summary`.',
              '`padding_mode=\'reflect\'` namesto ničel: v primeru je komentar, da se filter 6 uporablja predvsem na robovih slike – '
              'to povzroči padding z ničlami, z zrcaljenjem tega ni.'),
    'ucenje': ('imena `nn_train`, Adam z lr = 1e-3, MSELoss, ime datoteke modela `model_{noise_fn.__name__}.pt` in '
               'komentar v primeru: „Tukaj bi želeli videt eksperimentiranje z lr, funkcijo izgube in mogoče AdamW“.',
               'na ta komentar odgovarjajo naši poskusi (7 nastavitev), kosinusno zmanjševanje stopnje učenja in sproti generirani podatki.'),
    'ocena': ('imeni `nn_test` (vrne sliko, zašumljeno, filtrirano, SNR in PSNR – v istem vrstnem redu) in `nn_eval`, '
              'prikaz „original – zašumljena – filtrirana“ s SNR/PSNR v naslovu.',
              'ocena na 1000 slikah s histogrami, primerjava s klasičnimi filtri in navzkrižni test.'),
    'filtri': ('prikaz filtrov iz `model.filter_0.weight`, ločeno za aditivni in multiplikativni šum, ter slog komentarjev '
               '(npr. „filter nima dobro definirane oblike“).',
               'amplitudni spekter (FFT), vsota uteži, delež uporabe in karte uteži na generirani sliki.'),
    'foto': ('struktura: fotografija „original – filtrirana“, mreža uteži (3 × 3 slike „utezi n“) in povečave podrobnosti z '
             'komentarji (v primeru ptica na lubju in metulj).',
             'svoje fotografije (mačka, astronavtka, kava), poskus z dodanim šumom in PSNR na fotografijah.'),
}


def primer(D, key):
    vzeto, nase = PRIMER[key]
    D.note(f'**Iz profesorjevega primera (zapiski/report.ipynb):** {vzeto}  **Naše dodatno / drugače:** {nase}')


def extras(D, key):
    koda_ref(D, key)
    primer(D, key)
    navodila(D, key)
    if key in KAJCE:
        kajce(D, key)


def title_page(D):
    d = D.d

    def line(text, size, bold=False, before=0, after=6):
        par = d.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_before = Pt(before)
        par.paragraph_format.space_after = Pt(after)
        r = par.add_run(text); r.bold = bold; r.font.size = Pt(size)
        M.set_run_font(r._r, M.BODY_FONT)

    line('Napredna uporaba slik', 18, bold=True, before=120, after=24)
    line('Vaja 1: Odstranjevanje šuma z nevronsko mrežo', 20, bold=True, after=18)
    line('Preprosta priprava na zagovor', 16, after=8)
    line('(razlaga brez tehničnega predznanja, s primeri)', 12, after=200)
    line('Sabina Paurič', 14, bold=True, after=8)
    line('november 2026', 12)
    D.page_break()


def sec_kako(D):
    D.h('Kako uporabljati to gradivo', 1)
    D.p('Gradivo gre po istem vrstnem redu kot poročilo (porocilo.ipynb), ki ga boš kazala na zagovoru. '
        'Pri vsakem koraku so trije deli: **ideja** (kaj in zakaj, z vsakdanjim primerom), **kako smo naredili** '
        'in okvirček **Kaj povem na zagovoru** – dva ali trije stavki, ki jih lahko skoraj dobesedno poveš.')
    D.p('Na koncu so najpogostejša vprašanja s kratkimi odgovori in „plonk listek“ s ključnimi številkami. '
        'Podrobnejše razlage (formule, vsa koda) so v drugem dokumentu, Zagovor_Odstranjevanje_suma.docx.')
    D.p('**Slike:** vse slike so vzete iz tvojega poročila. Pod vsako je v oglatem oklepaju napisano, **kje v poročilu '
        'jo najdeš** (številka poglavja in naslov nad sliko), pod tem pa **Na sliki poglej:** – na kaj pokažeš, ko jo '
        'razlagaš. Nekaj slik je dodatnih za lažje razumevanje; te imajo oznako „ni v poročilu – dodatna razlaga“.')
    D.p('**Pri vsakem koraku so še:** povezava na dokument **Zagovor_koda.docx** (kje je razlaga kode), okvirček '
        '**„Iz profesorjevega primera“** (kaj smo vzeli iz zapiski/report.ipynb in kaj naredili po svoje), '
        '**kontrolni seznam navodil** in vprašanja **„Kaj pa če …?“**.')
    D.h('Profesorjev primer poročila – kaj nam je dal', 2)
    D.p('Profesor je priložil primer poročila (mapa zapiski, report.ipynb) kot izhodišče. Iz njega smo vzeli **ogrodje**: '
        'imena datotek in funkcij, seznam slojev mreže in zgradbo poročila. Kode v primeru ni bilo – samo klici funkcij – '
        'zato je bilo treba vse funkcije napisati na novo. Na zagovoru lahko poveš: „Poročilo sledi strukturi '
        'profesorjevega primera, dodani pa so poskusi, ki jih primer predlaga.“')
    D.table(['Iz primera', 'Kako smo uporabili'],
            [['imena: generate_image.py, generate_noise.py, noise_add, noise_mul', 'enaka imena in enaki argumenti'],
             ['seznam slojev mreže (Conv2d(1, 8, 11), 3 ResNetBlock, Conv2d(32, 8, 1), Softmax)', 'mreža natanko po tem seznamu'],
             ['EPSFilterNet, filter_0, nn_train, nn_test, nn_eval, `model_noise_add.pt` / `model_noise_mul.pt`', 'enaka imena, da poročilo sledi primeru'],
             ['komentar „eksperimentiranje z lr, funkcijo izgube in AdamW“', '7 poskusov v poglavju 4.1'],
             ['prikaz filtrov, uteži in povečav fotografij s komentarji', 'poglavji 6 in 7, z našimi komentarji'],
             ['opazka: „filter 6 se uporablja na robovih slike“ (padding z ničlami)', 'uporabili zrcaljenje (reflect), da tega ni']],
            'Kaj smo vzeli iz profesorjevega primera.', widths=[8.5, 7.5], size=10)
    D.h('Celotna vaja v 30 sekundah', 2)
    D.note('**Naredili smo program, ki iz zrnate (zašumljene) slike naredi čisto, robovi pa ostanejo ostri.** '
           'Ker za prave fotografije nimamo „čiste“ različice, smo si učne slike narisali sami (barvni liki), '
           'jim dodali šum in nevronsko mrežo učili, naj iz zašumljene slike vrne čisto. Mreža ima dva dela: '
           'prvi naredi 8 različno zglajenih različic slike, drugi za vsak piksel odloči, katero različico vzeti. '
           'Na 1000 testnih slikah mreža izboljša kakovost za okoli 14,5 dB, kar je približno 28-krat manjša '
           'napaka, in je boljša od klasičnih filtrov.')


def sec_uvod(D):
    D.h('1 Kaj delamo pri vaji', 1)
    D.p('**Šum** so naključne motnje v sliki: „zrnatost“ fotografije, posnete v temi, ali „sneg“ na stari televiziji. '
        'Vsak piksel je malo napačen: nekateri so preveč svetli, drugi pretemni, brez reda.')
    D.p('**Cilj:** šum odstraniti, pri tem pa ohraniti **robove** (meje med predmeti). To je težje, kot se sliši: '
        'najlažji način za odstranjevanje šuma je slika „zamegliti“, a takrat se zabrišejo tudi robovi. '
        'Želimo gladke površine in ostre robove hkrati.')
    D.p('Naloga ima pet delov in poročilo jim sledi:')
    D.numbered(['**generiranje učnih slik** (narišemo barvne like),',
                '**dodajanje šuma** (dva tipa: aditivni in multiplikativni),',
                '**nevronska mreža** z dvema vejama (izdelava in učenje),',
                '**ovrednotenje** z merama SNR in PSNR na 1000 slikah,',
                '**preizkus na pravih fotografijah** in prikaz naučenih filtrov.'])
    D.h('Najprej: kaj je za računalnik slika?', 2)
    D.p('Slika je **tabela številk**. Vsak kvadratek (piksel) ima tri številke: koliko je rdeče, zelene in modre '
        '(**RGB**). Pri nas so številke med **0 in 1**: 0 = nič svetlobe (črna), 1 = največ (polna barva). '
        'Naše slike so velike 256 × 256 pikslov, torej 65 536 pikslov po 3 številke.')
    D.table(['piksel', 'R (rdeča)', 'G (zelena)', 'B (modra)', 'barva'],
            [['primer 1', '1.0', '0.0', '0.0', 'čisto rdeča'],
             ['primer 2', '1.0', '1.0', '1.0', 'bela'],
             ['primer 3', '0.0', '0.0', '0.0', 'črna'],
             ['primer 4', '0.5', '0.5', '0.5', 'srednje siva']],
            'Primeri pikslov kot številk.', widths=[3, 3, 3, 3, 4])
    D.p('Ker je slika le tabela številk, lahko z njo računamo: šum je prištevanje naključnih števil, glajenje '
        'pa računanje povprečij sosednjih števil.')


def sec_generiranje(D):
    D.h('2 Korak 1: generiranje učnih slik', 1)
    D.h('Ideja', 2)
    D.p('Mrežo učimo tako, da ji pokažemo zašumljeno sliko in ji povemo, kakšna bi morala biti čista. Za to '
        'potrebujemo **pare: čista + zašumljena slika**. Pri pravih fotografijah čiste različice nimamo, zato si '
        'slike **narišemo sami**: tako čisto sliko vedno poznamo, šum pa dodamo sami.')
    D.p('**Primer iz življenja:** kot učiteljica, ki sama sestavi naloge in zato pozna vse rešitve. Učenec (mreža) '
        'rešuje, učiteljica takoj preveri in pove, koliko se je zmotil.')
    D.h('Kako smo naredili', 2)
    D.bullets([
        'prazna slika 256 × 256, pobarvana z **naključno barvo** (ozadje),',
        '**trikotniki in štirikotniki**: izberemo 3 ali 4 naključne točke in jih povežemo v lik ter zapolnimo – dajo **ostre robove in enobarvne ploskve**,',
        '**elipse**: naključno središče, dva naključna polmera in naključen kot zasuka – dajo **krivulje**,',
        '**zvezde**: eno središče in 4 ali 5 krakov, vsak krak je **črta** od središča navzven – dajo **tanke črte**,',
        'vsak lik ima **svojo naključno barvo**; na vsaki učni sliki je **5 likov vsake vrste** (20 likov),',
        'rišemo s knjižnico **OpenCV** in **anti-aliasingom**: robni piksli dobijo vmesno barvo, zato rob ni '
        '„stopničast“, ampak gladek kot na pravi fotografiji.'])
    D.p('**Primer anti-aliasinga:** če rdeča črta pokrije le pol piksla na beli podlagi, ta piksel ne postane '
        'rdeč ali bel, ampak rožnat (pol-pol). Brez tega bi bili robovi nazobčani kot stopnice.')
    rfig(D, IMG / 'nb_00.jpg', 'Slike samo s trikotniki (po 3 na sliko).',
         'poglavje 1, naslov „Generiranje slik – Trikotniki“',
         'vsak trikotnik ima svojo barvo, ozadje je vsakič drugačne barve. Pod to sliko so v poročilu enake vrstice '
         'za štirikotnike, elipse in zvezde.', 15)
    rfig(D, IMG / 'nb_03.jpg', 'Slike samo z zvezdami.',
         'poglavje 1, naslov „Generiranje slik – Zvezde“',
         'zvezda je narejena iz črt, ki gredo iz enega središča; nekatere imajo 4, nekatere 5 krakov, črte so različno debele.', 15)
    rfig(D, IMG / 'nb_04.jpg', 'Učne slike: na vsaki je 5 trikotnikov, 5 štirikotnikov, 5 elips in 5 zvezd.',
         'poglavje 1, naslov „Učni primerki“ (8 slik v dveh vrstah)',
         'na eni sliki najdeš vse štiri vrste likov; liki se prekrivajo. To je slika, ki jo navodila zahtevajo '
         '(„primeri, kjer so prikazani vsi liki“).', 15)
    rfig(D, IMG / 'nb_05.jpg', 'Povečan izsek učne slike – anti-aliasing.',
         'poglavje 1, slika takoj pod „Učni primerki“ (levo slika z belim kvadratkom, desno povečava)',
         'na desni povečavi rob črte ni oster prehod iz ene barve v drugo, ampak ima nekaj pikslov vmesne barve – to je anti-aliasing.', 14)
    extras(D, 'gen')
    D.note('**Kaj povem na zagovoru:** „Učne slike generiram sama, ker tako vedno poznam čisto sliko. Na vsako '
           'narišem po 5 trikotnikov, štirikotnikov, elips in zvezd v naključnih barvah, z anti-aliasingom, da so '
           'robovi gladki kot na fotografijah. Liki dajo mreži ostre robove, ploskve, krivulje in tanke črte.“')


def sec_sum(D):
    D.h('3 Korak 2: dodajanje šuma', 1)
    D.h('Dva tipa šuma', 2)
    D.p('**Aditivni (Gaussov) šum** – vsakemu pikslu **prištejemo** naključno število okoli 0. '
        'Večinoma so to majhna števila (npr. +0,05 ali −0,1), redko velika.')
    D.p('**Multiplikativni (pegast) šum** – vsak piksel **pomnožimo** z naključnim številom okoli 1 '
        '(npr. ×1,1 ali ×0,85).')
    D.table(['', 'aditivni', 'multiplikativni'],
            [['svetel piksel 0,8', '0,8 + 0,15 = 0,95', '0,8 × 1,15 = 0,92'],
             ['temen piksel 0,1', '0,1 + 0,15 = 0,25 (velika sprememba!)', '0,1 × 1,15 = 0,115 (skoraj nič)'],
             ['črn piksel 0,0', '0,0 + 0,15 = 0,15', '0,0 × 1,15 = 0,0 (ostane črn)']],
            'Isti „sunek“ šuma na različno svetlih pikslih.', widths=[4, 6, 6])
    D.p('Iz tabele vidiš glavno razliko: aditivni šum je **povsod enako močan**, multiplikativni pa je '
        '**sorazmeren svetlosti** – svetle površine so zelo zrnate, temne skoraj čiste.')
    D.h('Kaj je σ (sigma)?', 2)
    D.p('σ (standardni odklon) pove, **kako močan je šum** – kako daleč od 0 (ali od 1) so naključna števila '
        'v povprečju. σ = 0,1 je blag šum, σ = 0,3 močan. Po navodilih za **vsako sliko posebej** naključno '
        'izberemo σ med 0,1 in 0,3, da se mreža nauči odstranjevati šibek in močan šum.')
    D.h('Zakaj „clip“ (omejitev na 0–1)?', 2)
    D.p('Po dodajanju šuma lahko dobimo nesmiselne vrednosti: 0,95 + 0,2 = **1,15** (bolj kot 100 % svetlo) ali '
        '0,05 − 0,2 = **−0,15** (manj kot črno). Takih pikslov ni, zato jih **omejimo**: vse nad 1 postane 1, '
        'vse pod 0 postane 0. Navodila to zahtevajo z besedami „prepričajte se, da so vrednosti smiselne“.')
    rfig(D, IMG / 'nb_06.jpg', 'Zgoraj aditivni, spodaj multiplikativni šum pri σ = 0,1, 0,2 in 0,3.',
         'poglavje 2 „Dodajanje šuma“, prva slika (2 vrsti po 4 slike)',
         'od leve proti desni je šum vedno močnejši (PSNR v naslovu pada). V spodnji vrsti (multiplikativni) so '
         'temni liki skoraj čisti, svetli pa zelo zrnati; v zgornji vrsti so vsi enako zrnati.', 15)
    rfig(D, IMG / 'nb_07.jpg', 'Kako močna je napaka glede na svetlost piksla (σ = 0,2).',
         'poglavje 2, graf pod izpisom „σ: min=…, max=…“',
         'modra črta (aditivni) je skoraj ravna okoli 0,2 – šum je povsod enak; na robovih (0 in 1) pade zaradi clipa. '
         'Oranžna črta (multiplikativni) raste od 0 – pri črni ni šuma, pri svetlih pikslih ga je največ.', 12)
    extras(D, 'sum')
    D.note('**Kaj povem na zagovoru:** „Aditivni šum prištejem (povprečje 0), multiplikativnega pomnožim '
           '(povprečje 1). Moč šuma σ za vsako sliko naključno izberem med 0,1 in 0,3. Na koncu vrednosti '
           'omejim na 0–1. Multiplikativni šum je v temnih predelih skoraj ničen, ker je 0 krat karkoli 0.“')


def sec_ideja(D):
    D.h('4 Kako se šum odstranjuje – ideja pred mrežo', 1)
    D.h('Navadno glajenje: povprečje sosedov', 2)
    D.p('Najpreprostejši način: vsak piksel zamenjamo s **povprečjem sebe in sosedov**. Šum je naključen – nekateri '
        'sosedi so preveč svetli, drugi pretemni – zato se pri povprečenju izniči.')
    D.p('**Primer s številkami** (vrstica petih pikslov, prava svetlost je povsod 0,5):')
    D.eq('zašumljeno: 0,58   0,41   0,55   0,46   0,52   →   povprečje = 0,504 ≈ 0,5 ✓')
    D.p('Težava nastane na **robu**. Recimo, da so levo temni piksli (0,2), desno svetli (0,8):')
    D.eq('0,2   0,2   0,2  |  0,8   0,8   0,8   →   povprečje treh ob robu = (0,2 + 0,2 + 0,8)/3 = 0,4')
    D.p('Piksel na robu dobi vmesno sivo vrednost 0,4 – rob se **zabriše**. To je slabost navadnih filtrov.')
    D.h('Glajenje z ohranjanjem robov', 2)
    D.p('Rešitev: **ne povprečiti čez rob**. Piksel ob robu povprečimo samo s sosedi na **isti strani roba**. '
        'Če roba ni v bližini, lahko povprečimo z vsemi sosedi v krogu.')
    D.p('**Primer iz življenja:** računaš povprečno višino otrok v vrtcu. Če pomotoma v povprečje vzameš še nekaj '
        'odraslih iz sosednje sobe, dobiš napačen rezultat. Povprečje računaj samo znotraj „svoje skupine“.')
    rfig(D, IMG / 'preprosto_rob.png', 'Navadno povprečje rob zabriše, povprečje z ene strani ga ohrani.', None,
         'na srednjem grafu je prehod iz nizke v visoko vrednost položen (zabrisan), na desnem pa navpičen (oster).', 16)
    D.p('Na tej ideji temeljijo klasične metode (bilateralni filter, Kuwahara filter). Naša mreža se je '
        'nekaj podobnega naučila **sama** – to bomo videli pri naučenih filtrih.')


def sec_mreza(D):
    D.h('5 Korak 3: nevronska mreža', 1)
    D.h('Kaj je nevronska mreža (zelo preprosto)', 2)
    D.p('Nevronska mreža je **velik račun z veliko nastavljivimi števili** (uteži). Na začetku so uteži naključne in '
        'rezultat je slab. Med **učenjem** mreža vidi primer, izračuna rezultat, primerja ga s pravilnim in uteži '
        'malo popravi. Po več tisoč ponovitvah so uteži take, da rezultat postane dober.')
    D.p('**Primer iz življenja:** učenje metanja na koš. Vržeš, vidiš, da si zgrešil za 20 cm v levo, naslednjič malo '
        'popraviš. Mreža dela enako, le da popravlja 48 880 „mišic“ (uteži) hkrati.')
    D.h('Konvolucija = drseče okence', 2)
    D.p('**Filter** (konvolucija) je majhna tabela uteži, ki jo „drsimo“ čez sliko kot štampiljko. Za vsak piksel '
        'vzamemo okolico (pri nas 11 × 11 pikslov), vsak sosed se pomnoži s svojo utežjo, vse seštejemo – to je nova '
        'vrednost piksla.')
    D.table(['', '', ''],
            [['1/9', '1/9', '1/9'], ['1/9', '1/9', '1/9'], ['1/9', '1/9', '1/9']],
            'Primer filtra 3 × 3: vse uteži 1/9 = navadno povprečje 9 pikslov.', widths=[2, 2, 2])
    D.p('Če so uteži enake, dobimo povprečje. Če so večje le na desni strani, filter povprečuje samo desne sosede. '
        'Kakšne bodo uteži, se mreža nauči sama.')
    D.h('Zgradba naše mreže: dve veji', 2)
    rfig(D, IMG / 'arhitektura.png', 'Zgradba mreže: levo veja filtrov, desno veja, ki izbira filtre.',
         None, 'v poročilu tega diagrama ni – tam je v poglavju 3 ista zgradba zapisana kot koda (EPSFilterNet) in kot '
         'tabela torchinfo (vrstice Conv2d, ResNetBlock, Softmax). Diagram ti pomaga razumeti to tabelo.', 15)
    D.p('**Prva veja – 8 „čopičev“.** Sliko razrežemo na rdeči, zeleni in modri kanal. Vsak kanal posebej '
        'filtriramo z **8 filtri velikosti 11 × 11**. Dobimo 8 različno zglajenih različic slike (npr. ena gladi '
        'z leve, ena z desne, ena okroglo …). Filtri so **linearni** (samo množenje in seštevanje) – kot klasični '
        'filtri. Velikost slike ostane enaka, ker sliko na robu dopolnimo (padding).')
    D.p('**Druga veja – „šef“, ki izbira.** Ta veja pogleda sliko in za **vsak piksel** odloči, koliko vzeti od '
        'katerega izmed 8 filtrov. Zgrajena je iz treh **ResNet blokov** (32 kanalov, filtri 3 × 3). Na koncu '
        'konvolucija 1 × 1 da 8 števil na piksel, **softmax** pa jih spremeni v deleže, ki se seštejejo v 100 %.')
    rfig(D, IMG / 'preprosto_softmax.png', 'Softmax naredi iz poljubnih števil deleže (vsota 100 %).', None,
         'največje število (filter 3) dobi največji delež, negativno število pa skoraj 0 %.', 15)
    D.p('**Združitev – mešanje po receptu.** Za vsak piksel in vsak barvni kanal vzamemo 8 filtriranih vrednosti in '
        'jih zmešamo v deležih, ki jih je določila druga veja. Primer za en piksel:')
    D.eq('rezultat = 0,60 × (filter „z leve“) + 0,30 × (filter „okroglo“) + 0,10 × (ostali)')
    D.p('Tako dobimo 3 enobarvne slike (R, G, B), ki jih zložimo nazaj v barvno sliko. Ob robu bo „šef“ izbral '
        'filter, ki gladi z iste strani roba; na gladki površini pa okrogel filter. To je točno ideja glajenja '
        's ohranjanjem robov.')
    D.h('Gradniki druge veje v enem stavku', 2)
    D.bullets([
        '**ReLU** – negativne vrednosti postavi na 0, pozitivne pusti. Brez tega bi bila mreža le en velik linearen filter in se ne bi mogla „odločati“.',
        '**BatchNorm** – sproti „uravna“ številke na podobno velikost, da učenje teče hitreje in stabilneje (kot da vsem učencem daš test v isti težavnosti).',
        '**ResNet blok z residual povezavo** – vhod bloka se prišteje izhodu. Blok se torej uči le, *kaj dodati* k obstoječemu, ne vsega znova; učenje je lažje (kot popravljanje eseja namesto pisanja od začetka).',
        '**Softmax** – 8 števil spremeni v deleže od 0 do 100 %, ki se seštejejo v 100 %.'])
    extras(D, 'mreza')
    D.note('**Kaj povem na zagovoru:** „Prva veja sliko po kanalih filtrira z 8 naučljivimi filtri 11 × 11 brez '
           'aktivacije, torej linearno. Druga veja s tremi ResNet bloki in softmaxom za vsak piksel izračuna '
           '8 uteži, ki se seštejejo v 1. Izhod je utežena vsota filtriranih slik za vsak kanal posebej. Tako mreža '
           'za vsak piksel sama izbere, s katerim filtrom ga zgladiti.“')


def sec_ucenje(D):
    D.h('6 Korak 4: učenje mreže', 1)
    D.h('Kako poteka en korak učenja', 2)
    D.numbered([
        'narišemo 16 novih slik in jim dodamo šum,',
        'mreža iz zašumljenih slik naredi svoje „očiščene“ slike,',
        'izračunamo, koliko se razlikujejo od pravih čistih slik (**funkcija izgube**),',
        'optimizator **Adam** vse uteži malo popravi v smer, ki napako zmanjša,',
        'ponovimo – skupaj 6250 korakov × 16 slik = **100 000 slik** za vsak model.'])
    D.p('Ker so slike vsakič nove, mreža iste slike nikoli ne vidi dvakrat. Zato se ne more naučiti „na pamet“, '
        'ampak se mora naučiti splošnega pravila.')
    D.h('Funkcija izgube MSE na primeru', 2)
    D.p('**MSE** (srednja kvadratna napaka): za vsak piksel izračunamo razliko, jo kvadriramo in vzamemo povprečje.')
    D.eq('prave vrednosti: 0,5   0,8   |   mreža: 0,6   0,7   →   MSE = (0,1² + 0,1²) / 2 = 0,01')
    D.p('Kvadriranje pomeni, da so **velike napake kaznovane veliko bolj** kot majhne. Poleg MSE smo preizkusili še '
        '**RMSE** (koren iz MSE) in **MAE** (povprečje absolutnih razlik, brez kvadriranja).')
    D.h('Stopnja učenja (lr) in Adam', 2)
    D.p('**Primer iz življenja:** v megli se spuščaš v dolino. Vidiš le, v katero smer gre teren navzdol. '
        '**Stopnja učenja** je dolžina koraka: premajhen korak – prepočasi; prevelik – skačeš čez dolino sem in tja. '
        '**Adam** je „pameten pohodnik“, ki si zapomni prejšnje korake in za vsako utež sam prilagodi dolžino koraka.')
    D.h('Poskusi', 2)
    D.table(['nastavitev', 'PSNR [dB]', 'kaj smo se naučili'],
            [['Adam, lr = 0,001, MSE', '29,03', 'najboljše – izbrano za končno učenje'],
             ['AdamW (namesto Adam)', '29,03', 'enako; dodatna regularizacija ne pomaga, ker je podatkov neomejeno'],
             ['RMSE (namesto MSE)', '28,94', 'skoraj enako – isti cilj kot MSE'],
             ['MAE (namesto MSE)', '28,25', 'slabše; PSNR se računa iz MSE, zato je MSE najboljša izbira'],
             ['lr = 0,0003 (manjši korak)', '28,21', 'prepočasno učenje'],
             ['lr = 0,003 (večji korak)', '27,85', 'nestabilno, rezultat niha'],
             ['Dropout (namesto BatchNorm)', '27,36', 'najslabše; BatchNorm je boljši']],
            'Kratki poskusi (16 000 slik vsak) – višji PSNR je boljši.', widths=[5.5, 2.5, 8])
    rfig(D, IMG / 'nb_08.jpg', 'Poskusi: levo napaka med učenjem, desno kakovost (PSNR) za 7 nastavitev.',
         'poglavje 4.1 „Poskusi s parametri učenja“, graf nad tabelo nastavitev',
         'na desnem grafu so najvišje črte za Adam/AdamW z MSE. Ena črta zelo „skače“ – to je prevelik korak (lr = 0,003). '
         'Najnižja je Dropout.', 16)
    rfig(D, IMG / 'nb_09.jpg', 'Končno učenje: napaka pada (levo), kakovost raste (desno).',
         'poglavje 4.2 „Končno učenje“, graf pod izpisom konfiguracije modelov',
         'modra = aditivni, oranžna = multiplikativni šum. Na začetku se mreža hitro izboljšuje, potem vedno počasneje. '
         'Oranžna je višje, ker je multiplikativni šum lažji.', 15)
    extras(D, 'ucenje')
    D.note('**Kaj povem na zagovoru:** „Učila sem na 100 000 sproti generiranih slikah, po 16 naenkrat, z optimizatorjem '
           'Adam, stopnjo učenja 0,001 in funkcijo izgube MSE. To nastavitev sem izbrala s poskusi: primerjala sem '
           'stopnjo učenja, MSE, RMSE in MAE, Adam in AdamW ter BatchNorm in Dropout. En model sem naučila za aditivni, '
           'drugega za multiplikativni šum; vsak se je učil okoli 19 minut na grafični kartici.“')


def sec_ocena(D):
    D.h('7 Korak 5: ocenjevanje – SNR in PSNR', 1)
    D.h('Kaj pomenita', 2)
    D.p('Obe meri povesta, **koliko je slika podobna čisti sliki**. Merimo v **decibelih (dB)**. '
        '**Višja številka = boljša slika.**')
    D.bullets([
        '**PSNR** primerja napako z **največjo možno svetlostjo** (1).',
        '**SNR** primerja napako s **povprečno močjo slike** – zato je odvisen od tega, ali je slika svetla ali temna. '
        'Pri nas je SNR vedno okoli 5 dB nižji od PSNR, ker naše slike niso povsem bele.'])
    D.h('Kako si predstavljati decibele', 2)
    D.table(['izboljšanje', 'pomeni'],
            [['+3 dB', 'napaka (MSE) je približno 2-krat manjša'],
             ['+10 dB', 'napaka je 10-krat manjša'],
             ['+14,5 dB (naš rezultat)', 'napaka je približno 28-krat manjša'],
             ['+20 dB', 'napaka je 100-krat manjša']],
            'Decibeli so logaritemska lestvica.', widths=[6, 10])
    D.p('**Orientacija:** pod 20 dB je slika vidno zelo zašumljena, okoli 30 dB je dobra, nad 35 dB je skoraj ni '
        'mogoče ločiti od originala.')
    D.h('Rezultati na 1000 testnih slikah', 2)
    D.table(['', 'zašumljena', 'najboljši klasičen filter', 'naša mreža', 'izboljšanje'],
            [['aditivni šum', '15,5 dB', '24,5 dB (mediana)', '30,1 dB', '+14,6 dB'],
             ['multiplikativni šum', '20,3 dB', '28,2 dB (bilateralni)', '34,8 dB', '+14,5 dB']],
            'Povprečni PSNR na 1000 novih slikah, ki jih mreža med učenjem ni videla.', widths=[3.5, 2.8, 4.2, 2.8, 2.7])
    D.bullets([
        'mreža izboljša **vseh 1000 slik**,',
        'je za **približno 6 dB boljša** od najboljšega klasičnega filtra,',
        'več pridobi pri slikah z **močnejšim šumom**,',
        'multiplikativna slika je že na začetku boljša (20 dB proti 15 dB), ker je ta šum v temnih predelih šibek.'])
    rfig(D, IMG / 'nb_10.jpg', 'Porazdelitev PSNR in SNR na 1000 slikah – aditivni šum.',
         'poglavje 5.1 „Aditivni šum“, graf pod tabelo rezultatov',
         'modri stolpci (zašumljene slike) so levo okoli 15 dB, oranžni (filtrirane) desno okoli 30 dB – mreža je vse '
         'slike premaknila v desno. Desni graf: pri močnejšem šumu (levo) je izboljšanje večje.', 16)
    rfig(D, crop('primeri_add.jpg', 'preprosto_primer_add.jpg', 0.0, 0.5),
         'Aditivni šum: original, zašumljena, očiščena slika.',
         'poglavje 5.3 „Primeri filtriranja generiranih slik“, prva velika slika (prvi dve vrsti)',
         'v naslovu srednje slike je PSNR zašumljene (okoli 15 dB), v naslovu desne PSNR očiščene (okoli 30 dB). '
         'Robovi likov na desni so ostri, ploskve skoraj brez zrn.', 15)
    rfig(D, crop('primeri_mul.jpg', 'preprosto_primer_mul.jpg', 0.0, 0.5),
         'Multiplikativni šum: original, zašumljena, očiščena slika.',
         'poglavje 5.3, druga velika slika (prvi dve vrsti)',
         'zrnatost je najbolj vidna na svetlih likih; očiščena slika je skoraj enaka originalu (okoli 35 dB).', 15)
    rfig(D, IMG / 'nb_14.jpg', 'Povečava: original, šum, klasični bilateralni filter, naša mreža.',
         'poglavje 5.3, zadnja slika (2 vrsti po 4 povečave)',
         'pri aditivnem šumu (zgoraj) bilateralni filter pusti veliko zrn, mreža pa da gladke ploskve z ostrimi robovi. '
         'PSNR je napisan nad vsako sliko.', 15)
    extras(D, 'ocena')
    D.note('**Kaj povem na zagovoru:** „Kakovost merim s PSNR in SNR v decibelih – več je bolje. Na 1000 novih slikah '
           'mreža izboljša PSNR za okoli 14,5 dB, kar pomeni 28-krat manjšo napako, in je za okoli 6 dB boljša '
           'od klasičnih filtrov, kot sta mediana in bilateralni filter.“')


def sec_filtri(D):
    D.h('8 Naučeni filtri in kje jih mreža uporablja', 1)
    D.p('Navodila zahtevajo, da pokažemo 8 filtrov prve veje, ločeno za oba tipa šuma. Na sliki je vsak filter '
        'kvadratek 11 × 11: **rdeče = pozitivne uteži** (ta sosed šteje), **modro = negativne**.')
    rfig(D, IMG / 'nb_15.jpg', 'Naučeni filtri za aditivni šum (zgoraj) in njihov spekter (spodaj).',
         'poglavje 6.1 „Filtri mreže za odstranjevanje aditivnega šuma“',
         'zgornja vrsta: 8 kvadratkov = 8 filtrov. Poglej, kje je temno rdeča „gmota“: pri filtru 0 desno, pri 2 levo, '
         'pri 5 spodaj, pri 4 zgoraj. Nad vsakim je napisana vsota (Σ) in kako pogosto se uporablja („upor.“).', 16)
    D.h('Kaj vidimo – razlaga brez formul', 2)
    D.bullets([
        '**Večina filtrov ni na sredini.** Filter 0 ima rdečo maso desno od središča, filter 2 levo, filter 5 spodaj, '
        'filter 4 zgoraj. Vsak torej **povprečuje samo z ene strani** – to je točno ideja iz poglavja 4 (ne povprečiti čez rob).',
        '**Filter 3** povprečuje iz široke okolice – primeren za velike gladke površine.',
        '**Filter 7** je majhen in na sredini – piksel skoraj ne spremeni. Mreža ga uporablja na **tankih črtah**, ki jih ne sme razmazati.',
        'Filtri za multiplikativni šum so **zelo podobni**: mreža je neodvisno odkrila enak princip.'])
    D.h('Karte uteži – kateri filter kje', 2)
    rfig(D, IMG / 'nb_16.jpg', 'Naučeni filtri za multiplikativni šum.',
         'poglavje 6.2 „Filtri mreže za odstranjevanje multiplikativnega šuma“',
         'filtri so podobni kot v 6.1 (spet levo, spodaj, zgoraj). Filter 0 je „razmetan“ – tega se mreža ni naučila do konca.', 16)
    rfig(D, IMG / 'nb_17.jpg', 'Uteži druge veje: svetlo = tu se ta filter veliko uporablja; desno spodaj izbran filter za vsak piksel.',
         'poglavje 6.3 „Kje mreža uporablja posamezen filter“, prva slika (model_noise_add)',
         'na mapah uteži so obrisi likov: ob robu je ena stran svetla, druga temna. Barvna karta desno spodaj pove, '
         'kateri filter je zmagal pri vsakem pikslu (barve so razložene na lestvici 0–7).', 16)
    D.p('Na kartah se lepo vidi: ob vsakem robu je utež enostranskega filtra **na eni strani svetla, na drugi temna**. '
        'Mreža torej za piksel izbere filter, ki leži na isti strani roba. Na gladkih površinah prevladujeta filtra 3 in 2, '
        'na tankih črtah zvezd pa filter 7.')
    extras(D, 'filtri')
    D.note('**Kaj povem na zagovoru:** „Mreža se je sama naučila enostranskih filtrov, ki povprečujejo samo z leve, desne, '
           'zgoraj ali spodaj. Ob robu za piksel izbere tistega, ki leži na isti strani roba, zato rob ostane oster. '
           'To je podobno klasičnemu Kuwahara filtru. Na gladkih površinah uporablja širok filter, na tankih črtah '
           'pa skoraj identiteto.“')


def sec_foto(D):
    D.h('9 Prave fotografije', 1)
    D.p('Mrežo smo preizkusili na treh prostih testnih fotografijah (mačka, astronavtka, skodelica kave). Ker zanje '
        'nimamo čiste različice, je ocena **kvalitativna** – gledamo z očmi, kaj se je ohranilo in kaj izgubilo. '
        'Naredili smo dva preizkusa: mrežo smo uporabili na originalu in na fotografiji z dodanim šumom.')
    rfig(D, IMG / 'nb_19.jpg', 'Uporabljene fotografije: mačka, astronavtka, kava.',
         'poglavje 7 „Delovanje na resničnih fotografijah“, prva slika', None, 15)
    rfig(D, crop('nb_20.jpg', 'preprosto_macka.jpg', 0.0, 0.49),
         'Mačka: original, mreža na originalu, dodan šum, mreža na zašumljeni sliki.',
         'poglavje 7.1, naslov „Mačka – model_noise_add“ (prvi dve vrsti velike slike)',
         'barvni okvirčki na zgornji vrsti označujejo izseke, ki so spodaj povečani. Na 2. stolpcu je dlaka zglajena v ploskve, '
         'oko pa ostane ostro. V naslovu 4. stolpca je PSNR po čiščenju (27,5 dB).', 16)
    rfig(D, crop('nb_21.jpg', 'preprosto_astronavtka.jpg', 0.0, 0.52),
         'Astronavtka: obraz in našitek.',
         'poglavje 7.1, naslov „Astronavtka – model_noise_add“ (prvi dve vrsti)',
         'na obrazu so oči, obrvi in usta ostri, koža pa gladka. Na našitku (v poročilu tretja vrsta) besedilo ni več berljivo.', 16)
    D.h('Kaj opazimo', 2)
    D.bullets([
        '**Ohrani se:** obris očesa, zenica, odsev v očesu, rob nosu, obrisi predmetov – **izraziti robovi**.',
        '**Izgubi se:** dlaka, brki, tekstura lesa, drobno besedilo na našitku – **fine teksture**.',
        'Na originalu dobi slika videz **„oljne slike“ ali risanke**: ploskve ene barve z ostrimi mejami.'])
    D.h('Zakaj?', 2)
    D.p('Mreža se je učila **samo na risbah z enobarvnimi liki** – teksture (dlake, lesa) ni videla nikoli. Zato vsako '
        'drobno teksturo razume kot šum in jo zgladi. **Primer iz življenja:** kot nekdo, ki je vse življenje gledal '
        'le risanke – vse, kar ni lepa enobarvna ploskev, se mu zdi „umazanija“.')
    D.p('Zanimivost: pri **šibkem šumu** (σ = 0,1) je na fotografijah klasični bilateralni filter enako dober ali boljši, '
        'ker mreža skupaj s šumom odstrani tudi teksturo. Pri močnem šumu je mreža veliko boljša. Rešitev bi bila: '
        'v učne slike dodati tudi teksture ali prave fotografije.')
    D.h('Model za multiplikativni šum', 2)
    D.p('Model za multiplikativni šum gladi manj, ker je med učenjem videl šibkejši šum (v temnih predelih ga skoraj ni).')
    rfig(D, crop('nb_24.jpg', 'preprosto_macka_mul.jpg', 0.0, 0.49),
         'Mačka z modelom za multiplikativni šum.',
         'poglavje 7.2, naslov „Mačka – model_noise_mul“ (prvi dve vrsti)',
         'v primerjavi s sliko zgoraj (model za aditivni šum) je ohranjenega več: dlaka okoli očesa in del brkov.', 16)
    extras(D, 'foto')
    D.note('**Kaj povem na zagovoru:** „Na fotografijah mreža ohrani izrazite robove, kot so oči in obrisi, fine '
           'teksture, kot so dlaka in brki, pa zgladi v ploskve. Razlog je v učnih podatkih: učila se je samo na '
           'enobarvnih likih, zato teksturo razume kot šum. Izboljšala bi jo z učenjem na slikah s teksturami.“')


def sec_predstavitev(D):
    D.h('10 Vodič po poročilu na zagovoru', 1)
    D.p('Ko boš odprla porocilo.ipynb, pojdi po poglavjih. Za vsako: kaj pokažeš in kaj na kratko poveš.')
    D.table(['poglavje v poročilu', 'kaj pokažeš', 'kaj poveš'],
            [['1 Generiranje', 'slike z liki, povečava roba', 'zakaj umetne slike, 5 likov vsake vrste, anti-aliasing'],
             ['2 Šum', 'slike s šumom, graf napake', 'prištevanje / množenje, σ 0,1–0,3, clip'],
             ['3 Mreža', 'kodo EPSFilterNet, izpis torchinfo', 'dve veji, 8 filtrov 11 × 11, ResNet, softmax, mešanje'],
             ['4 Učenje', 'tabelo poskusov, krivulje', 'Adam, lr 0,001, MSE, 100 000 slik, zakaj ta izbira'],
             ['5 Ovrednotenje', 'tabeli za 1000 slik', '+14,5 dB, boljše od klasičnih filtrov za ~6 dB'],
             ['6 Filtri', 'slike filtrov, karte uteži', 'enostranski filtri, izbira po strani roba'],
             ['7 Fotografije', 'povečave mačke, astronavtke', 'robovi ohranjeni, teksture izgubljene, zakaj'],
             ['8 Zaključek', 'zaključne točke', 'povzetek v 3 stavkih']],
            'Kaj pokazati pri posameznem poglavju.', widths=[3.5, 5, 7.5], size=10)
    D.h('Kontrolni seznam za oddajo', 2)
    navodila(D, 'oddaja')
    D.h("Tri vrstice kode, ki jih moraš znati razložiti (iz neural_network.py, malo poenostavljeno)", 2)
    D.code("# 1) prva veja: vsak barvni kanal posebej skozi istih 8 filtrov\n"
           "y = self.filter_0(x.reshape(b * c, 1, h, w))\n"
           "# 2) druga veja: 8 deležev (uteži) za vsak piksel\n"
           "weights = self.softmax(self.classifier(self.resnet(x)))\n"
           "# 3) mešanje: utežena vsota 8 filtriranih slik\n"
           "out = (filtered * weights.unsqueeze(1)).sum(dim=2)")
    D.bullets([
        '**1. vrstica:** tri barvne kanale „zložimo enega pod drugega“, da gredo vsi skozi istih 8 filtrov kot enobarvne slike.',
        '**2. vrstica:** ResNet bloki → konvolucija na 8 kanalov → softmax = 8 deležev za vsak piksel.',
        '**3. vrstica:** vsak filtriran rezultat pomnožimo z njegovim deležem in seštejemo – dobimo očiščeno sliko.'])


VPRASANJA = [
    ('Zakaj ste generirali umetne slike?', 'Ker za učenje potrebujemo čisto sliko kot „pravilni odgovor“. Pri narisanih slikah jo vedno poznamo.'),
    ('Zakaj anti-aliasing?', 'Da so robovi gladki kot na pravih fotografijah, ne stopničasti. Tako je mreža bolj uporabna na fotografijah.'),
    ('Kakšna je razlika med aditivnim in multiplikativnim šumom?', 'Aditivni se prišteje in je povsod enako močan. Multiplikativni se pomnoži in je sorazmeren svetlosti – v temnih predelih ga skoraj ni.'),
    ('Zakaj omejite vrednosti na 0–1 (clip)?', 'Ker svetlost ne more biti manjša od 0 ali večja od 1. Navodila zahtevajo smiselne vrednosti.'),
    ('Kaj dela prva veja?', 'Vsak barvni kanal filtrira z 8 naučljivimi filtri 11 × 11. Dobimo 8 različno zglajenih različic.'),
    ('Zakaj je prva veja linearna (brez aktivacije)?', 'Ker želimo, da so to pravi filtri kot pri klasični obdelavi slik – utežena povprečja sosedov. „Odločanje“ je naloga druge veje.'),
    ('Kaj dela druga veja?', 'Za vsak piksel določi, koliko vzeti od katerega filtra. Na koncu softmax da 8 deležev z vsoto 100 %.'),
    ('Zakaj softmax?', 'Da so uteži pozitivne in se seštejejo v 1 – rezultat je tako mešanica filtrov in svetlost se ohrani.'),
    ('Kaj je residual povezava?', 'Vhod bloka prištejemo izhodu. Blok se uči le popravek, kar olajša in pospeši učenje.'),
    ('Kaj dela BatchNorm?', 'Sproti normalizira vrednosti na podobno velikost, da je učenje hitrejše in stabilnejše.'),
    ('Zakaj ostane velikost slike enaka?', 'Ker sliko na robu dopolnimo (padding 5 pikslov za filter 11 × 11), tako ima vsak piksel celotno okolico.'),
    ('Koliko slik ste uporabili za učenje?', '100 000 za vsak model (6250 korakov po 16 slik), vsakič nove, generirane sproti.'),
    ('Zakaj Adam in lr = 0,001?', 'Ker je dal v poskusih najboljši rezultat. Manjši lr je bil prepočasen, večji nestabilen.'),
    ('Kaj je PSNR in kaj pomeni +14,5 dB?', 'Mera podobnosti s čisto sliko v decibelih, več je bolje. +14,5 dB pomeni približno 28-krat manjšo napako.'),
    ('Razlika SNR in PSNR?', 'PSNR primerja napako z največjo svetlostjo (1), SNR s povprečno močjo slike. Pri nas je SNR okoli 5 dB nižji.'),
    ('Kaj so naučeni filtri?', 'Večinoma enostranski: povprečijo samo z ene strani središča. Mreža jih ob robu izbere tako, da ne povprečuje čez rob.'),
    ('Zakaj mreža na fotografijah zgladi dlako in brke?', 'Ker v učnih slikah ni bilo teksture. Vsako fino teksturo razume kot šum.'),
    ('Kako bi mrežo izboljšali?', 'Učila bi jo na slikah s teksturami ali na pravih fotografijah, dlje in z več filtri.'),
    ('Zakaj dva modela?', 'Šuma sta različna, zato vsak model dobro odstrani svoj tip. Navzkrižni test je pokazal, da je namenski model vedno boljši.'),
    ('Kako ste preverili, da koda dela pravilno?', 'Z avtomatskimi testi (38 testov: velikosti, šum, arhitektura, metrike) in s preverjanjem rezultatov.'),
]


def sec_vprasanja(D):
    D.h('11 Najpogostejša vprašanja – kratki odgovori', 1)
    for i, (q, a) in enumerate(VPRASANJA, 1):
        par = D.d.add_paragraph()
        par.paragraph_format.space_after = Pt(1)
        par.paragraph_format.keep_with_next = True
        D._inline(par, f'**{i}. {q}**')
        D.p(a, WD_ALIGN_PARAGRAPH.LEFT)


def sec_plonk(D):
    D.h('12 Plonk listek – ključne številke', 1)
    D.table(['kaj', 'vrednost'],
            [['velikost učne slike', '256 × 256 pikslov, RGB, vrednosti 0–1'],
             ['liki na sliki', '5 trikotnikov, 5 štirikotnikov, 5 elips, 5 zvezd (4–5 krakov)'],
             ['moč šuma σ', 'naključno 0,1–0,3 za vsako sliko'],
             ['aditivni / multiplikativni', 'prištej N(0, σ) / pomnoži z N(1, σ), nato clip na 0–1'],
             ['prva veja', '8 filtrov 11 × 11, linearni, za vsak kanal R, G, B'],
             ['druga veja', '3 ResNet bloki, 32 kanalov, 3 × 3, BatchNorm, ReLU → 1 × 1 na 8 → softmax'],
             ['število uteži', '48 880'],
             ['učenje', 'Adam, lr = 0,001, MSE, paket 16, 100 000 slik, ~19 min na model'],
             ['ovrednotenje', '1000 novih slik, SNR in PSNR'],
             ['aditivni šum', 'PSNR 15,5 → 30,1 dB (+14,6 dB)'],
             ['multiplikativni šum', 'PSNR 20,3 → 34,8 dB (+14,5 dB)'],
             ['proti klasičnim filtrom', 'okoli 6 dB bolje (mediana, bilateralni)'],
             ['naučeni filtri', 'enostranski (levo, desno, gor, dol), širok, skoraj identiteta'],
             ['fotografije', 'robovi ohranjeni, teksture (dlaka, brki, les) izgubljene']],
            'Vse pomembne številke na enem mestu.', widths=[5, 11], size=11)
    D.note('**Zaključni stavek:** „Mreža se je sama naučila glajenja z ohranjanjem robov: za vsak piksel izbere filter, '
           'ki ne povprečuje čez rob. Na umetnih slikah zmanjša napako za 28-krat, na fotografijah ohrani robove, '
           'izgubi pa fine teksture, ker jih v učnih podatkih ni bilo.“')


def build():
    draw_edge_example()
    draw_softmax_example()
    D = M.Doc()
    # Vsako glavno poglavje (korak) se začne na novi strani.
    D.d.styles['Heading 1'].paragraph_format.page_break_before = True
    title_page(D)
    toc_short(D)
    sec_kako(D)
    sec_uvod(D)
    sec_generiranje(D)
    sec_sum(D)
    sec_ideja(D)
    sec_mreza(D)
    sec_ucenje(D)
    sec_ocena(D)
    sec_filtri(D)
    sec_foto(D)
    sec_predstavitev(D)
    sec_vprasanja(D)
    sec_plonk(D)
    keep_tables_together(D)
    M.footer_page_numbers(D)
    D.save(OUT)
    print('Shranjeno:', OUT, '| slik:', D.fig_n, '| tabel:', D.tab_n)
    M.fill_toc_with_word(OUT)


if __name__ == '__main__':
    build()
