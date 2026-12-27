"""Razlaga kode po korakih, po domače + predstavitev v živo – Vaja 1: Odstranjevanje šuma.

Zagon:  python zagovor/make_docx_koda.py
Kodo prebere neposredno iz .py datotek in iz porocilo.ipynb (nič ni prepisano ročno).
"""
import ast
import textwrap

import nbformat
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

import make_docx as M

OUT = M.HERE / 'Zagovor_koda.docx'


def nb_func(name):
    """Izvorna koda funkcije, definirane v eni izmed celic porocilo.ipynb."""
    nb = nbformat.read(str(M.ROOT / 'porocilo.ipynb'), 4)
    for c in nb.cells:
        if c.cell_type == 'code' and f'def {name}(' in c.source:
            src = '\n'.join(l for l in c.source.splitlines() if not l.startswith('%'))
            for node in ast.parse(src).body:
                if isinstance(node, ast.FunctionDef) and node.name == name:
                    lines = src.splitlines()[node.lineno - 1:node.end_lineno]
                    return textwrap.dedent('\n'.join(lines))
    raise KeyError(name)


def block(D, title, src, explain, where=None, primer=None):
    """Naslov, koda, razlaga po domače in (po potrebi) oznaka, kaj je iz profesorjevega primera."""
    D.h(title, 3)
    if where:
        par = D.d.add_paragraph()
        D._inline(par, f'*Kje:* {where}'.replace('*Kje:*', '**Kje:**'))
    D.code(src)
    par = D.d.add_paragraph()
    par.paragraph_format.keep_with_next = True
    D._inline(par, '**Po domače:**')
    D.bullets(explain)
    if primer:
        D.note('**Iz profesorjevega primera (zapiski/report.ipynb):** ' + primer)


# ======================================================================================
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
    line('Razlaga kode po korakih', 16, after=8)
    line('(po domače, za zagovor) in predstavitev v živo', 12, after=200)
    line('Sabina Paurič', 14, bold=True, after=8)
    line('november 2026', 12)
    D.page_break()


def toc_short(D):
    par = D.d.add_paragraph()
    r = par.add_run('Kazalo'); r.bold = True; r.font.size = Pt(16)
    M.set_run_font(r._r, M.BODY_FONT)
    M.add_field(D.d.add_paragraph(), r'TOC \o "1-2" \h \z \u',
                'Desni klik → Posodobi polje → Posodobi celotno tabelo.')


def sec_0(D):
    D.h('0 Kako brati ta dokument in kako je koda organizirana', 1)
    D.p('Poglavja gredo v istem vrstnem redu kot poročilo in dokument Zagovor_preprosto.docx. Pri vsaki funkciji je '
        '**prava koda** (prebrana neposredno iz datotek), pod njo pa razlaga **po domače**. Ni ti treba znati '
        'programirati – dovolj je, da veš, kaj posamezen del dela in zakaj.')
    D.table(['Datoteka', 'Kaj je v njej', 'Poglavje tukaj'],
            [['generate_image.py', 'risanje učnih slik z liki', '1'],
             ['generate_noise.py', 'dodajanje aditivnega in multiplikativnega šuma', '2'],
             ['neural_network.py', 'mreža EPSFilterNet, učenje, ocenjevanje, metrike', '3, 4, 5'],
             ['train.py', 'skripta, ki je naučila modela (poskusi + končno učenje)', '4'],
             ['porocilo.ipynb', 'poročilo: kliče funkcije iz .py datotek, nariše slike in tabele', '6'],
             ['models/*.pt', 'shranjeni naučeni modeli (uteži)', '4, 7']],
            'Datoteke naloge.', widths=[4, 9, 3])
    D.h('Nekaj besed, ki se ponavljajo v kodi', 2)
    D.table(['v kodi', 'pomeni'],
            [['def ime(...):', 'začetek funkcije – „recept“, ki ga lahko pokličemo z imenom'],
             ['class Ime:', 'načrt za objekt (npr. mrežo) – združuje podatke (uteži) in funkcije'],
             ['import', 'naloži knjižnico (numpy, cv2 = OpenCV, torch = PyTorch)'],
             ['np.', 'NumPy – računanje s tabelami števil (slike)'],
             ['cv2.', 'OpenCV – risanje in obdelava slik'],
             ['torch / nn.', 'PyTorch – nevronske mreže (nn = gradniki mrež)'],
             ['rng', 'generator naključnih števil (random number generator)'],
             ['tenzor', 'večdimenzionalna tabela števil v PyTorchu, npr. (16, 3, 256, 256) = 16 slik, 3 kanali, 256 × 256'],
             ['# besedilo', 'komentar – za ljudi, računalnik ga preskoči'],
             ['"""besedilo"""', 'docstring – opis funkcije na njenem začetku']],
            'Slovarček za branje kode.', widths=[4, 12], size=10)


def sec_1(D):
    F = 'generate_image.py'
    D.h('1 Generiranje slik – generate_image.py', 1)
    D.p('Ta datoteka nariše eno učno sliko: naključno ozadje in na njem like. Funkcija, ki jo kličemo od zunaj, je '
        '**generate_image**; ostale so pomočnice za posamezne like.')
    block(D, 'Konstante za risanje', M.lines_of(F, '_RNG = np.random', '_SCALE = 1'),
          ['`_RNG` je skupni generator naključnih števil, če ne podamo svojega.',
           '`_SHIFT = 4`: OpenCV riše samo v celih pikslih. S shift=4 mu koordinate podamo v **šestnajstinkah piksla** '
           '(2⁴ = 16), zato so robovi z anti-aliasingom bolj natančni in gladki.'])
    block(D, 'random_color – naključna barva', M.code_of(F, 'random_color'),
          ['Vrne tri cela števila od 0 do 255 (R, G, B). OpenCV riše v tem območju; na koncu sliko delimo z 255, da dobimo 0–1.'])
    block(D, 'draw_polygon – trikotnik ali štirikotnik', M.code_of(F, 'draw_polygon'),
          ['Najprej izbere naključno **središče** (cx, cy) in naključen **polmer** r (od 15 pikslov do 35 % slike).',
           'Okoli središča naključno izbere 3 ali 4 točke (`n_points`).',
           '`np.arctan2` izračuna kot vsake točke glede na težišče, `argsort` jih uredi po kotu. Tako gremo okoli lika '
           'v krogu in se stranice ne sekajo (sicer bi štirikotnik lahko postal „metuljček“).',
           '`cv2.fillPoly` nariše zapolnjen lik v naključni barvi; `LINE_AA` = anti-aliasing.'])
    block(D, 'draw_ellipse – elipsa', M.code_of(F, 'draw_ellipse'),
          ['Naključno središče, dva naključna polmera (polosi) in kot zasuka od 0 do 180°.',
           '`0, 360` pomeni celo elipso (od kota 0 do 360), `thickness=-1` pomeni zapolnjeno.'])
    block(D, 'draw_star – zvezda', M.code_of(F, 'draw_star'),
          ['`n_rays = rng.integers(4, 6)` da 4 ali 5 (zgornja meja 6 ni vključena).',
           'Kraki so razporejeni okoli kroga (2π / število krakov) z malo naključnega odmika, da zvezde niso preveč pravilne.',
           'Za vsak krak izračuna konico (kosinus in sinus kota × dolžina) in nariše **črto** od središča do konice.',
           'Debelina črt je naključno 1–4 piksle, vsa zvezda ima eno barvo.'])
    block(D, 'generate_image – celotna slika', M.code_of(F, 'generate_image'),
          ['Ustvari prazno sliko velikosti height × width × 3 in jo pobarva z naključno barvo (ozadje).',
           'Sestavi seznam likov, npr. 5 × „triangle“, 5 × „quadrilateral“, … in ga **premeša**, da se liki rišejo v '
           'naključnem vrstnem redu (noben tip ni vedno na vrhu).',
           'Za vsak lik pokliče ustrezno funkcijo iz slovarja `_DRAWERS`.',
           'Na koncu sliko pretvori v decimalna števila in deli z 255 → vrednosti od 0 do 1.'],
          where='kliče se v poročilu (poglavje 1) in med učenjem v make_batch',
          primer='ime datoteke, ime funkcije in vrstni red argumentov (višina, širina, trikotniki, štirikotniki, elipse, zvezde) – primer kliče generate_image(256, 256, 5, 5, 5, 5). Notranjost funkcije smo napisali sami.')


def sec_2(D):
    F = 'generate_noise.py'
    D.h('2 Dodajanje šuma – generate_noise.py', 1)
    block(D, 'random_sigma – naključna moč šuma', M.code_of(F, 'random_sigma'),
          ['Vrne naključno število med 0,1 in 0,3 (enakomerno). Kličemo ga za **vsako sliko posebej**, kot zahtevajo navodila.'])
    block(D, 'noise_add – aditivni šum', M.code_of(F, 'noise_add'),
          ['Če σ ni podan (`std is None`), ga izbere naključno.',
           '`rng.normal(0.0, std, size=img.shape)` naredi tabelo naključnih števil enake velikosti kot slika: povprečje 0, '
           'razpršenost σ. Vsak piksel in vsak barvni kanal dobi svoje število.',
           '`img + noise` – šum prištejemo.',
           '`np.clip(..., 0.0, 1.0)` – vse pod 0 postane 0, vse nad 1 postane 1 (smiselne vrednosti).'])
    block(D, 'noise_mul – multiplikativni šum', M.code_of(F, 'noise_mul'),
          ['Enako kot zgoraj, le da je povprečje šuma **1** in sliko z njim **pomnožimo** (`img * noise`).',
           'Ker 0 × karkoli = 0, črni piksli ostanejo črni – zato je ta šum v temnih predelih šibak.'],
          primer='imeni noise_add in noise_mul ter klic noise_add(img, std). Notranjost smo napisali po navodilih.')


def sec_3(D):
    F = 'neural_network.py'
    D.h('3 Nevronska mreža – neural_network.py', 1)
    D.p('Mreža je zapisana kot dva razreda: **ResNetBlock** (en gradnik druge veje) in **EPSFilterNet** (cela mreža). '
        'V PyTorchu ima vsak tak razred dva dela: `__init__` (kaj mreža vsebuje – sloje z utežmi) in `forward` '
        '(kako podatki tečejo skozi sloje).')
    block(D, 'Izbira naprave (grafična kartica ali procesor)', M.lines_of(F, 'device = torch.device', 'device = torch.device'),
          ['Če je na voljo grafična kartica NVIDIA (CUDA), računamo na njej (veliko hitreje), sicer na procesorju.'])
    block(D, 'ResNetBlock – gradnik druge veje', M.code_of(F, 'ResNetBlock'),
          ['**V __init__:** dve konvoluciji 3 × 3 (`conv1`, `conv2`), po vsaki normalizacija (`BatchNorm2d`, ali `Dropout2d`, '
           'če tako izberemo), in ReLU.',
           '`padding=\'same\'` – izhod je enako velik kot vhod.',
           '`skip` je residual povezava. Če ima vhod enako kanalov kot izhod (32 → 32), je to `Identity` (vhod se samo '
           'prenese). Pri prvem bloku (3 → 32) mora vhod dobiti 32 kanalov, zato je tu majhna konvolucija 1 × 1.',
           '**V forward:** conv1 → BN → ReLU → conv2 → BN, nato **prištejemo vhod** (`y + self.skip(x)`) in še enkrat ReLU.'],
          primer='zaporedje slojev v bloku: Conv2d(3 ali 32, 32, 3) → BatchNorm2d ali Dropout2d → ReLU → Conv2d(32, 32, 3) → BatchNorm2d ali Dropout2d → Identity → ReLU. Konvolucijo 1 × 1 za prvi blok (3 → 32) smo dodali sami, ker se kanali ne ujemajo.')
    block(D, 'EPSFilterNet.__init__ – sestavni deli mreže', M.code_of(F, 'EPSFilterNet.__init__'),
          ['`filter_0` = **prva veja**: `Conv2d(1, 8, 11)` – en vhodni kanal (en barvni kanal naenkrat), 8 izhodnih (8 filtrov), velikost 11 × 11.',
           '`padding = 11 // 2 = 5` – sliko na robu dopolnimo s 5 piksli, da ostane enako velika. `reflect` pomeni, da robne '
           'piksle zrcalimo (namesto ničel, ki bi dale temen rob).',
           '`bias=False` – filter je čista utežena vsota sosedov, brez prištete konstante.',
           'Začetne uteži: vse okoli 1/121 (povprečni filter) + malo naključnega šuma, da se filtri med seboj razlikujejo.',
           '**Druga veja:** zanka naredi 3 ResNet bloke (3 → 32, 32 → 32, 32 → 32) in jih zloži v `nn.Sequential` (enega za drugim).',
           '`classifier` – konvolucija 1 × 1, ki 32 kanalov pretvori v 8 (en kanal za vsak filter).',
           '`Softmax(dim=1)` – čez teh 8 kanalov naredi deleže, ki se seštejejo v 1.'],
          primer='ime razreda EPSFilterNet(n_filts=8, resnet_filters=[32, 32, 32]), ime filter_0, Conv2d(1, 8, 11), Conv2d(32, 8, 1) in Softmax(dim=1). Po svoje: reflect padding (v primeru opazka, da se filter 6 uporablja na robovih – posledica ničel) in začetne uteži okoli povprečnega filtra.')
    block(D, 'filter_branch – prva veja', M.code_of(F, 'EPSFilterNet.filter_branch'),
          ['Vhod ima obliko (B, 3, H, W): B slik, 3 kanali.',
           '`reshape(b * c, 1, h, w)` – **trik**: tri barvne kanale „zložimo“ v ločene enobarvne slike. Iz 16 barvnih slik '
           'dobimo 48 enobarvnih; vse gredo skozi **istih 8 filtrov**.',
           'Rezultat (B·3, 8, H, W) spet preoblikujemo v (B, 3, 8, H, W): za vsako sliko, vsak kanal, 8 filtriranih različic.'])
    block(D, 'weight_branch – druga veja', M.code_of(F, 'EPSFilterNet.weight_branch'),
          ['Barvna slika gre skozi 3 ResNet bloke → konvolucijo 1 × 1 → softmax. Izhod (B, 8, H, W): za vsak piksel 8 uteži z vsoto 1.'])
    block(D, 'forward – združitev obeh vej', M.code_of(F, 'EPSFilterNet.forward'),
          ['`filtered` (B, 3, 8, H, W) in `weights` (B, 8, H, W).',
           '`weights.unsqueeze(1)` doda dimenzijo za barvni kanal → (B, 1, 8, H, W), da se iste uteži uporabijo za R, G in B.',
           '`filtered * weights…` pomnoži vsako filtrirano različico z njeno utežjo, `.sum(dim=2)` sešteje čez 8 filtrov.',
           'Rezultat (B, 3, H, W) je očiščena barvna slika. Funkcija vrne tudi uteži, da jih lahko narišemo (poglavje 6 poročila).'],
          primer='mreža vrne dva izhoda – v primeru pred_list[0] (slika) in pred_list[1] (uteži). Način združevanja je opisan v navodilih.')


def sec_4(D):
    F = 'neural_network.py'
    D.h('4 Učenje – nn_train in train.py', 1)
    block(D, 'to_tensor in to_image – pretvorba slik', M.code_of(F, 'to_tensor') + '\n\n' + M.code_of(F, 'to_image'),
          ['Slika v NumPy ima obliko (višina, širina, 3), PyTorch pa želi (število slik, 3, višina, širina). '
           '`transpose(0, 3, 1, 2)` premeša osi.',
           '`to_image` naredi obratno in vrednosti še omeji na 0–1 (`np.clip`), da jih lahko prikažemo.'])
    block(D, 'make_batch – en paket učnih parov', M.code_of(F, 'make_batch'),
          ['Nariše `batch_size` (16) novih čistih slik s po 5 liki vsake vrste.',
           'Vsaki doda šum (`noise_fn` je noise_add ali noise_mul) z njenim naključnim σ.',
           'Vrne (zašumljene, čiste) kot tenzorja – vhod in „pravilni odgovor“ za mrežo.'])
    block(D, 'nn_train – zanka učenja', M.code_of(F, 'nn_train'),
          ['`model.to(device)` – mrežo prenese na grafično kartico.',
           'Na začetku naredi **validacijsko množico** 32 slik s fiksnim semenom (12345) – vedno iste slike, na katerih '
           'spremljamo napredek.',
           '`n_steps = n_samples // batch_size` – 100 000 / 16 = 6250 korakov.',
           '**En korak:** `model.train()` (način učenja) → nov paket → `out, _ = model(x)` (napoved) → `loss = loss_fn(out, y)` (napaka) → '
           '`optimizer.zero_grad()` (pobriši stare popravke) → `loss.backward()` (izračunaj, kako spremeniti vsako utež) → '
           '`optimizer.step()` (popravi uteži) → `scheduler.step()` (zmanjšaj stopnjo učenja, če je razpored podan).',
           'Vsakih `val_every` korakov: `model.eval()` in `torch.no_grad()` (samo računanje, brez učenja) – izračun PSNR na validacijskih slikah.',
           'Vse sproti shrani v slovar `hist` (zgodovina), iz katerega v poročilu narišemo krivulje učenja.'],
          primer='ime nn_train in argumenti (model, optimizer, loss_fn, število, img_size, noise_fn). Validacijo, zgodovino in razpored stopnje učenja smo dodali sami.')
    block(D, 'save_model in load_model – shranjevanje', M.code_of(F, 'save_model') + '\n\n' + M.code_of(F, 'load_model'),
          ['`save_model` shrani uteži (`state_dict`), zgodovino učenja in nastavitve v datoteko .pt.',
           '`load_model` iz nastavitev zgradi enako mrežo, vanjo naloži uteži in jo preklopi v način `eval`. To naredi '
           'poročilo v poglavju 4.2, zato ni treba ponovno učiti.'])
    T = 'train.py'
    block(D, 'train.py – nastavitve poskusov', M.lines_of(T, 'EXPERIMENTS = [', ']'),
          ['Seznam sedmih nastavitev, ki smo jih primerjali (poglavje 4.1 poročila). Vsaka se uči 16 000 slik.'],
          primer='komentar „Tukaj bi želeli videt eksperimentiranje z lr, funkcijo izgube in mogoče AdamW“ – ti poskusi so odgovor nanj. Ime datoteke modela `model_noise_add.pt` oziroma `model_noise_mul.pt` (v primeru model_ + ime funkcije šuma) je tudi iz primera.')
    block(D, 'train.py – run_final (končno učenje)', M.code_of(T, 'run_final'),
          ['Za vsak tip šuma: `torch.manual_seed(0)` (ponovljiv začetek) → nova mreža → optimizator Adam z lr = 0,001.',
           '`CosineAnnealingLR` – stopnja učenja se po kosinusni krivulji zmanjša do 5 % začetne; proti koncu so koraki '
           'manjši in uteži se umirijo.',
           'Pokliče `nn_train` za 100 000 slik in model shrani v `models/model_noise_add.pt` oziroma `model_noise_mul.pt`.',
           'Zagon iz ukazne vrstice: `python train.py final` (traja okoli 19 minut na model na grafični kartici).'])


def sec_5(D):
    F = 'neural_network.py'
    D.h('5 Ocenjevanje – snr, psnr, nn_eval', 1)
    block(D, 'snr in psnr – meri kakovosti', M.code_of(F, 'snr') + '\n\n' + M.code_of(F, 'psnr'),
          ['**SNR:** energija čiste slike (vsota kvadratov) deljeno z energijo napake, nato `10 · log10` → decibeli.',
           '**PSNR:** `peak` = 1 (največja svetlost) deljeno s povprečno kvadratno napako (MSE), nato `10 · log10`.',
           '`max(err, 1e-12)` prepreči deljenje z 0, če sta sliki popolnoma enaki.',
           'Računamo v `float64` (večja natančnost).'])
    block(D, 'denoise – očisti eno sliko', M.code_of(F, 'denoise'),
          ['`@torch.no_grad()` – samo uporaba mreže, brez učenja (hitreje, manj pomnilnika).',
           '`model.eval()` – BatchNorm uporablja shranjena povprečja iz učenja.',
           'Sliko pretvori v tenzor, jo pošlje skozi mrežo in vrne očiščeno sliko ter 8 map uteži. To funkcijo '
           'uporabljamo za fotografije in pri predstavitvi v živo.'])
    block(D, 'nn_test – ena testna slika', M.code_of(F, 'nn_test'),
          ['Nariše eno novo sliko, ji doda šum in jo očisti z `denoise`.',
           'Vrne 7 stvari: čisto, zašumljeno in očiščeno sliko ter SNR in PSNR očiščene in zašumljene slike – za prikaz v poglavju 5.3.'],
          primer='ime in natanko isti vrstni red izhodov kot v primeru: img, img_noise, img_filt, snr_filt, psnr_filt, snr_noise, psnr_noise.')
    block(D, 'nn_eval – ocena na 1000 slikah', M.code_of(F, 'nn_eval'),
          ['Seme 2024 – drugačno kot pri učenju (1) in validaciji (12345), zato so to **nove slike**, ki jih mreža ni videla.',
           'V paketih po 25 slik: naredi čiste in zašumljene slike, jih očisti z mrežo (`clamp(0, 1)` = omejitev na 0–1).',
           'Za vsako sliko izračuna SNR in PSNR zašumljene in očiščene slike. Vrne tabele po 1000 števil, iz katerih v '
           'poročilu izračunamo povprečja in narišemo histograme.'],
          primer='ime nn_eval (model, img_size, število slik, noise_fn). V primeru je 10 ponovitev, mi po navodilih 1000 slik.')


def sec_6(D):
    D.h('6 Celice poročila – filtri, uteži, fotografije', 1)
    D.p('Te funkcije niso v .py datotekah, ampak v celicah poročila, ker služijo samo za prikaz.')
    block(D, 'classic_filters – klasični filtri za primerjavo', nb_func('classic_filters'),
          ['Gaussov filter 5 × 5, medianin filter 5 × 5 in bilateralni filter iz OpenCV. Z njimi primerjamo mrežo v poglavju 5.'],
          where='poročilo, poglavje 5 (celica pod formulami SNR/PSNR)')
    block(D, 'show_filters – prikaz naučenih filtrov', nb_func('show_filters'),
          ['`model.filter_0.weight` so uteži prve veje – 8 tabel 11 × 11. Vsako nariše kot sliko (rdeče = pozitivno, modro = negativno).',
           'Pod vsako nariše še amplitudni spekter (`np.fft.fft2`), ki pokaže, katere frekvence in smeri filter prepušča.',
           'V naslov napiše vsoto uteži (Σ) in kako pogosto se filter uporablja.'],
          where='poročilo, poglavje 6.1 in 6.2',
          primer='prikaz filters = model.filter_0.weight in risanje filters[n, 0] za n = 0…7. Spekter, vsoto in delež uporabe smo dodali sami.')
    block(D, 'show_weights – karte uteži', nb_func('show_weights'),
          ['Pokliče `denoise`, ki vrne tudi uteži druge veje, in nariše 8 map (svetlo = velika utež).',
           '`w.argmax(0)` za vsak piksel pove, kateri filter ima največjo utež – to je barvna karta desno spodaj.'],
          where='poročilo, poglavje 6.3 in 7 (uteži na fotografiji mačke)',
          primer='prikaz uteži w = pred_list[1] kot mreža slik „utezi n“. Barvno karto izbranega filtra (argmax) smo dodali sami.')
    block(D, 'compare_photo – fotografija in povečave', nb_func('compare_photo'),
          ['Pokaže 4 stolpce: original, mreža na originalu, fotografija z dodanim šumom, mreža na zašumljeni.',
           '`crops` so pravokotniki (y0, y1, x0, x1), ki jih nariše kot okvirčke in spodaj prikaže povečane.'],
          where='poročilo, poglavje 7',
          primer='prikaz original – filtrirana in povečave podrobnosti (v primeru z set_xlim/set_ylim). Mi prikažemo izseke kot okvirčke in dodamo poskus z umetnim šumom.')


def sec_7(D):
    D.h('7 Predstavitev v živo', 1)
    D.p('Profesor lahko reče: „Pokaži, kaj se zgodi, če …“. Tu so recepti, ki jih kopiraš v **novo celico na koncu '
        'poročila**. Vse uporabljajo iste funkcije, kot jih uporablja poročilo.')
    D.h('7.1 Odpiranje in zagon poročila', 2)
    D.numbered(['Odpri `porocilo.ipynb` v VS Code, PyCharm ali Jupyter (iz mape Odstranjevanje-suma).',
                'Izberi okolje (kernel) `.venv` iz mape projekta.',
                '**Run All** (zaženi vse celice). Ker sta modela shranjena v `models/`, se ne učita znova – vse se izvede v nekaj minutah.',
                'Za novo celico: klikni pod zadnjo celico → **+ Code**, prilepi recept, zaženi s **Shift + Enter**.'])
    D.note('**Nasvet:** dan pred zagovorom enkrat naredi **Run All** in preveri, da se vse izvede brez napak. Vsi recepti '
           'spodaj so bili preizkušeni 28. 11. 2026 in delujejo; številke v „Kaj pričakovati“ so iz tega preizkusa '
           '(pri tebi bodo malo drugačne, ker so slike naključne).')
    D.h('7.2 Spremeni moč šuma', 2)
    D.code("img = generate_image(256, 256, 5, 5, 5, 5)\n"
           "noisy = noise_add(img, 0.5)              # σ = 0.5 (zamenjaj število)\n"
           "filt, _ = denoise(model_add, noisy)\n"
           "fig, ax = plt.subplots(1, 3, figsize=[15, 5])\n"
           "for a, s, t in zip(ax, [img, noisy, filt],\n"
           "                   ['original', f'šum, PSNR {psnr(img, noisy):.1f} dB', f'mreža, PSNR {psnr(img, filt):.1f} dB']):\n"
           "    a.imshow(s); a.set_title(t); a.set_axis_off()\n"
           "plt.show()")
    D.p('Za multiplikativni šum zamenjaj `noise_add` z `noise_mul` in `model_add` z `model_mul`. **Kaj pričakovati:** pri '
        'σ = 0,5 (močneje kot med učenjem) mreža še vedno veliko pomaga, vendar ostane več šuma: v preizkusu aditivni '
        'šum 9,2 dB → 20,3 dB, multiplikativni 12,2 dB → 24,2 dB (pri σ do 0,3 je bilo okoli 30 oziroma 35 dB).')
    D.h('7.3 Drugačni liki', 2)
    D.code("img = generate_image(256, 256, 0, 0, 0, 10)   # samo 10 zvezd (trikotniki, štirikotniki, elipse, zvezde)\n"
           "plt.imshow(img); plt.axis('off'); plt.show()")
    D.p('Štiri števila za velikostjo pomenijo število trikotnikov, štirikotnikov, elips in zvezd. Rezultat lahko '
        'nato očistiš kot v 7.2.')
    D.h('7.4 Lastna fotografija', 2)
    D.code("img = cv2.imread('slike/moja.jpg')                        # ime svoje datoteke v mapi slike/\n"
           "img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255\n"
           "img = cv2.resize(img, None, fx=0.5, fy=0.5)               # pomanjšaj, če je velika\n"
           "noisy = noise_add(img, 0.2)\n"
           "filt, _ = denoise(model_add, noisy)\n"
           "fig, ax = plt.subplots(1, 3, figsize=[18, 6])\n"
           "for a, s, t in zip(ax, [img, noisy, filt], ['original', 'šum σ=0.2', 'mreža']):\n"
           "    a.imshow(s); a.set_title(t); a.set_axis_off()\n"
           "plt.show()")
    D.bullets(['OpenCV bere barve v vrstnem redu modra-zelena-rdeča, zato je potreben `cvtColor` v RGB.',
               'Deljenje z 255 pretvori vrednosti v 0–1, kot jih pozna mreža.',
               'Za fotografijo brez šuma napiši `filt, _ = denoise(model_add, img)` – vidiš, katere teksture mreža zgladi.',
               '**Kaj pričakovati:** v preizkusu (fotografija mačke, pomanjšana na pol) 14,4 dB → 26,4 dB.'])
    D.h('7.5 Pokaži uteži na poljubni sliki', 2)
    D.code("_ = show_weights(model_add, noisy, 'uteži na moji sliki')")
    D.p('Uporabi funkcijo iz poglavja 6.3 poročila na sliki iz 7.2 ali 7.4.')
    D.h('7.6 Kratko učenje v živo (okoli 25 sekund)', 2)
    D.code("m = EPSFilterNet()                                        # nova, nenaučena mreža\n"
           "opt = torch.optim.Adam(m.parameters(), lr=1e-3)\n"
           "h = nn_train(m, opt, torch.nn.MSELoss(), 1600, img_size, noise_add, val_every=25)   # 100 korakov\n"
           "print('PSNR po 1600 slikah:', h['val_psnr'][-1])")
    D.p('Pokaže, da se mreža iz naključnih uteži hitro začne učiti. **Kaj pričakovati:** v preizkusu je po 100 korakih '
        '(23 sekund) PSNR 26,4 dB – zašumljene slike imajo okoli 15 dB. Za primerjavo spremeni `lr=1e-3` v `lr=1e-1` '
        '(prevelik korak): v preizkusu je bil PSNR le 23,5 dB.')
    D.h('7.7 Če zvezek na tvojem računalniku ne deluje', 2)
    D.bullets(['**Pokaži porocilo.html** v brskalniku – vsebuje vse rezultate in slike.',
               '**Google Colab:** na colab.research.google.com naloži porocilo.ipynb, .py datoteke in mapo models/ (ali poženi učenje), '
               'nato Run All.',
               '**Napaka „An Application Control policy has blocked this file“:** to je Windows Smart App Control, ki blokira '
               'PyTorch. Na tvojem računalniku je bil izklopljen 28. 11. 2026, zato se to ne bi smelo več zgoditi; na drugem '
               'računalniku pa ga je treba izklopiti (Varnost sistema Windows → Nadzor aplikacij in brskalnika) in ga ponovno zagnati.'])


def build():
    D = M.Doc()
    # Vsak korak (glavno poglavje) se začne na novi strani.
    D.d.styles['Heading 1'].paragraph_format.page_break_before = True
    title_page(D)
    toc_short(D)
    sec_0(D)
    sec_1(D)
    sec_2(D)
    sec_3(D)
    sec_4(D)
    sec_5(D)
    sec_6(D)
    sec_7(D)
    M.footer_page_numbers(D)
    D.save(OUT)
    print('Shranjeno:', OUT, '| tabel:', D.tab_n)
    M.fill_toc_with_word(OUT)


if __name__ == '__main__':
    build()
