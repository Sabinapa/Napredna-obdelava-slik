"""Zagovor_koda.docx: razlaga kode po korakih, po domače, in predstavitev v živo.

Zagon:  python zagovor/make_docx_koda.py      (koda se prebere neposredno iz .py datotek)
"""
import docx_orodja as M
from recepti import RECEPTI


def block(D, title, src, explain, where=None, primer=None):
    D.h(title, 3)
    if where:
        D.p(f'**Kje:** {where}', M.LEFT)
        D.d.paragraphs[-1].paragraph_format.keep_with_next = True
    D.code(src)
    par = D.d.add_paragraph()
    par.paragraph_format.keep_with_next = True
    D._inline(par, '**Po domače:**')
    D.bullets(explain)
    if primer:
        D.note('**Iz profesorjevega primera (zapiski/report.ipynb):** ' + primer)


def sec_0(D):
    D.h('0 Kako brati ta dokument', 1)
    D.p('Poglavja gredo v istem vrstnem redu kot poročilo in Zagovor_preprosto.docx. Pri vsaki funkciji je **prava koda**, '
        'pod njo pa razlaga **po domače**. Ni ti treba znati vsake vrstice na pamet. Vedeti moraš, kaj posamezen del dela in zakaj.')
    D.table(['Datoteka', 'Kaj je v njej', 'Poglavje'],
            [['dataset.py', 'fotografije, izpis besedila, augmentacija, generator slik', '1, 2'],
             ['neural_network.py', 'mreža U-Net, učenje, uporaba na poljubni sliki', '3, 4, 6'],
             ['train.py', 'nastavitve in zagon celotnega učenja', '4'],
             ['helper.py', 'metriki IoU in Dice, ovrednotenje', '5'],
             ['porocilo.ipynb', 'poročilo: kliče zgornje funkcije, nariše slike in tabele', '6'],
             ['models/*.pt', 'shranjene naučene mreže (uteži)', '4, 7']],
            'Datoteke naloge.', widths=[4, 9.5, 2.5])
    D.table(['v kodi', 'pomeni'],
            [['def ime(...):', 'začetek funkcije: „recept“, ki ga pokličemo z imenom'],
             ['class Ime:', 'načrt za objekt, npr. mrežo; združuje uteži in funkcije'],
             ['self.', '„moj“: podatek, ki pripada temu objektu'],
             ['np. / cv2. / torch.', 'knjižnice NumPy (tabele), OpenCV (slike), PyTorch (mreže)'],
             ['rng', 'generator naključnih števil'],
             ['tenzor', 'večdimenzionalna tabela, npr. (32, 3, 256, 256) = 32 slik, 3 barvni kanali, 256 × 256'],
             ['logit', 'surova ocena mreže za piksel; pozitivna = besedilo, negativna = ozadje'],
             ['batch', 'paket slik, ki jih mreža obdela hkrati (pri nas 32)']],
            'Slovarček za branje kode.', widths=[4, 12], size=10)


def sec_1(D):
    F = 'dataset.py'
    D.h('1 Fotografije DIV2K – dataset.py', 1)
    block(D, 'load_dataset – priprava fotografij', M.code_of(F, 'load_dataset'),
          ['Poišče vse slike v mapi in jih uredi po imenu. Z `start` in `stop` vzame samo del, npr. prvih 700.',
           'Velike slike PNG se odpirajo počasno. Zato jih enkrat odpre in shrani v hitrejši obliki `.npy` (mapa cache).',
           'Vrne **poti** do datotek in ne samih slik, ker bi bilo vseh slik za več GB pomnilnika.'],
          primer='ime `load_dataset(pot)`. Dodana sta start in stop, da učne in testne fotografije ločimo. V primeru je pri testni '
                 'množici opozorilo „TRAIN-TEST SPLIT!!“, ker sta obe brali isto mapo.')
    block(D, 'random_crop – naključen izrez', M.code_of(F, 'random_crop'),
          ['`mmap_mode` pomeni: z diska preberi samo tisti del slike, ki ga potrebuješ.',
           'Naključno izbere zgornji levi kot in izreže želeno velikost.'])


def sec_2(D):
    F = 'dataset.py'
    D.h('2 Generiranje slik z besedilom – dataset.py', 1)
    block(D, 'random_text – naključno besedilo', M.code_of(F, 'random_text'),
          ['`CHARS` so male in velike črke ter števke. Vsak znak je s 15 % verjetnostjo presledek.',
           'Prvi znak nikoli ni presledek, da vrstica ni prazna.'])
    block(D, '_draw_hershey – izpis z OpenCV', M.code_of(F, '_draw_hershey'),
          ['Naključno izbere eno od pisav OpenCV in izračuna merilo, da bo črka visoka, kot želimo.',
           '`thickness` je debelina črte: naključno 5–20 % višine črke.',
           '`cv2.putText` napiše belo besedilo (255) na črno masko. `LINE_AA` naredi mehke robove.'])
    block(D, '_draw_truetype – izpis z računalniškimi pisavami', M.code_of(F, '_draw_truetype'),
          ['Enako kot prej, le da uporabi pisave, kot so Arial, Times ali Impact. Take so tudi na pravih napisih.',
           'Debelino dodatno spremeni z obrobo (`stroke_width`).'])
    block(D, 'random_text_mask – maska z besedilom', M.code_of(F, 'random_text_mask'),
          ['Izbere višino črk med približno 14 in 110 piksli. Zaradi logaritma so majhne črke enako pogoste kot velike.',
           'Iz višine izračuna, koliko znakov in vrstic gre na sliko.',
           'V 60 % primerov uporabi pisave TrueType, sicer pisave OpenCV.'])
    block(D, 'random_augmentation in augment_matrix', M.code_of(F, 'random_augmentation') + '\n\n' + M.code_of(F, 'augment_matrix'),
          ['Prva funkcija izbere **kot, skalo in zrcaljenje**. Večinoma je kot majhen (do 15°), ker je tudi pravo besedilo skoraj vodoravno.',
           'Druga jih združi v eno tabelo 2 × 3 (afina matrika), ki pove, kam se premakne vsak piksel.',
           'Skala je vsaj 0,72. Tako v končni izrez pri nobenem kotu ne pride črn rob.'])
    block(D, 'photo_texture in camera_effects', M.code_of(F, 'photo_texture') + '\n\n' + M.code_of(F, 'camera_effects'),
          ['`photo_texture`: v polovici primerov vzame navaden izrez druge fotografije, v polovici pa majhen košček poveča. Barva črk je tedaj skoraj enotna.',
           '`camera_effects`: „vrže kocko“ za vsak učinek posebej. `if rng.random() < 0.6` pomeni: naredi v 60 % primerov.',
           '`GaussianBlur` zamegli, `rng.normal` doda šum, `imencode` in `imdecode` sliko shranita kot JPEG in jo spet odpreta.',
           '`np.clip` poskrbi, da vrednosti ostanejo med 0 in 255.'],
          where='poročilo, poglavje 2.4',
          primer='tega v primeru in navodilih ni. Dodano je zato, ker prva naučena mreža na pravih fotografijah skoraj ni našla besedila.')
    block(D, '__getitem__ – ena učna slika', M.code_of(F, 'TextSegmentationDataset.__getitem__'),
          ['Številka slike določi vsa naključna števila, zato je ista številka vedno ista slika.',
           '**1.** Nariše besedilo in ga zavrti. Če ga v izrezu ostane premalo, poskusi znova.',
           '**2.** Izbere dve **različni** fotografiji in ju zmeša: `(1 - soft) * B + soft * F`.',
           '**3.** Sliko zavrti z **isto** matriko kot masko, da se ujemata. Vrednosti deli z 255, da so med 0 in 1.',
           '**4.** Doda učinke kamere na celi sliki, maske ne spremeni.',
           '`transpose(2, 0, 1)` prestavi barvne kanale na prvo mesto, kot pričakuje PyTorch.'],
          primer='ime `data_generator(slike, velikost, število)` in uporaba z DataLoader. Vsebine generatorja v primeru ni.')


def sec_3(D):
    F = 'neural_network.py'
    D.h('3 Mreža U-Net – neural_network.py', 1)
    names = 'imena razredov (UNet, DownBlock, UpBlock, Two_Conv2dBatchNorm2dReLU) in število parametrov, ki se vidijo v izpisu torchinfo. Kode razredov v primeru ni.'
    block(D, 'Two_Conv2dBatchNorm2dReLU – osnovni gradnik', M.code_of(F, 'Two_Conv2dBatchNorm2dReLU'),
          ['Dvakrat zapored: konvolucija 3 × 3 (išče vzorce), BatchNorm (uravna številke), ReLU (negativne postavi na 0).',
           '`padding=1` doda en piksel roba, zato slika ostane enako velika.'], primer=names)
    block(D, 'DownBlock – navzdol', M.code_of(F, 'DownBlock'),
          ['Najprej dve konvoluciji. Rezultat si **zapomni** (`skip`), nato ga z MaxPool pomanjša na polovico.',
           'Vrne oboje: pomanjšano sliko za naprej in shranjeno za preskočno povezavo.'])
    block(D, 'UpBlock – navzgor', M.code_of(F, 'UpBlock'),
          ['`self.up` sliko poveča na dvojno velikost.',
           '`torch.cat` jo zloži skupaj s shranjeno sliko iz Down bloka. Zato je kanalov dvakrat več.',
           'Dve konvoluciji združita obe informaciji: **kaj** je na sliki in **kje** točno.'])
    block(D, 'UNet – cela mreža', M.code_of(F, 'UNet'),
          ['Trije koraki navzdol (32, 64, 128 filtrov), dno (256), trije koraki navzgor (128, 64, 32).',
           '`self.out` je konvolucija 1 × 1, ki iz 32 kanalov naredi eno število za vsak piksel (logit). Sigmoide ni, ker jo vsebuje funkcija izgube.',
           '`skip1` gre v `up1`, `skip2` v `up2`, `skip3` v `up3`: vedno se povežeta bloka z enakim številom filtrov.'])


def sec_4(D):
    F = 'neural_network.py'
    D.h('4 Učenje – nn_train in train.py', 1)
    block(D, 'Nastavitve', M.lines_of('train.py', 'IMG_SIZE = 256', 'VAL_SEED = 1'),
          ['Vse nastavitve učenja so na enem mestu. `LR` je hitrost učenja, `P_EMPTY` delež učnih slik brez besedila.'],
          primer='Adam, BCEWithLogitsLoss, batch 32, 1024 učnih in 256 validacijskih slik. Primer ima hitrost učenja 1e-5, '
                 'tu je uporabljena vrednost iz navodil, 1e-4.')
    block(D, 'EpochSampler – vsako epoho nove slike', M.code_of('train.py', 'EpochSampler'),
          ['V prvi epohi da številke 0–1023, v drugi 1024–2047 in tako naprej. Druga številka pomeni drugo sliko.',
           'Mreža zato nikoli ne vidi iste slike dvakrat.'])
    block(D, 'nn_train – en korak učenja', M.code_of(F, 'nn_train', 'model.train()', 'n += len(x)'),
          ['Slike in maske prenese na grafično kartico.',
           '`zero_grad` pobriše stare popravke, `out = model(x)` je napoved, `loss_fn` izračuna napako.',
           '`backward` ugotovi, v katero smer popraviti vsako utež, `step` jih popravi.',
           '`autocast` in `scaler` omogočata hitrejše računanje z manj natančnimi števili (float16), kjer to ne škodi.'],
          primer='klic `nn_train(model, train_loader, val_loader, epochs, optimizer, loss_fn, history)` in slovar history. '
                 'Dodana so natančnost, IoU in shranjevanje.')
    block(D, 'validate – preverjanje po vsaki epohi', M.code_of(F, 'validate'),
          ['`torch.no_grad()` in `model.eval()`: mreža tu samo odgovarja, **ne uči se**.',
           'Na 256 slikah z drugimi fotografijami izmeri napako, natančnost in IoU.'])
    block(D, 'Shranjevanje modela', M.code_of(F, 'nn_train', 'done = epoch + 1', 'save_checkpoint'),
          ['`model_best.pt` se shrani vedno, ko je validacijska napaka najnižja doslej.',
           'Po 100, 300, 500 in 1000 epohah se shrani še ločena kopija za primerjavo.',
           '`checkpoint.pt` vsebuje vse, da se lahko učenje po prekinitvi nadaljuje.'])


def sec_5(D):
    F = 'helper.py'
    D.h('5 Ocenjevanje – helper.py', 1)
    block(D, 'calculate_iou', M.code_of(F, 'calculate_iou'),
          ['`a & b`: piksli, ki so besedilo v **obeh** maskah (presek). `a | b`: piksli, ki so besedilo v **vsaj eni** (unija).',
           'IoU je presek deljeno unija. Če sta obe maski prazni, je napoved pravilna, zato vrne 1.'])
    block(D, 'calculate_dice_coeff', M.code_of(F, 'calculate_dice_coeff'),
          ['Dvakrat presek, deljeno z vsoto velikosti obeh mask.'],
          primer='imeni `calculate_iou` in `calculate_dice_coeff` ter izpis povprečje +- standardni odklon.')
    block(D, 'evaluate – vseh 1000 slik', M.code_of(F, 'evaluate'),
          ['Slike pošlje skozi mrežo v paketih, sigmoida da verjetnost, prag je 0,5.',
           'Metriki izračuna za **vsako sliko posebej**, da lahko poročamo povprečje in standardni odklon.'])


def sec_6(D):
    D.h('6 Uporaba na fotografiji – predict', 1)
    block(D, 'predict', M.code_of('neural_network.py', 'predict'),
          ['Sprejme fotografijo poljubne velikosti. Po želji jo pomanjša (`max_side`).',
           'Rob dopolni z zrcaljenjem, da sta širina in višina deljivi z 8, ker mreža sliko trikrat razpolovi.',
           'Vrne verjetnost besedila za vsak piksel, v izvirni velikosti.'],
          where='poročilo, poglavje 6 (funkcija show_photo)',
          primer='zadnja celica primera naloži sliko, jo pretvori v tenzor in prikaže izhod. Dopolnjevanje roba je dodano, zato deluje pri vsaki velikosti.')


def sec_7(D):
    D.h('7 Predstavitev v živo', 1)
    D.p('Recepte kopiraš v **novo celico na koncu poročila**. Pred tem enkrat zaženi vse celice (**Run All**). Mreže ni treba '
        'znova učiti, ker je shranjena.')
    D.numbered(['Odpri `porocilo.ipynb` iz mape semanticna-segmentacija in izberi okolje `.venv`.',
                'Klikni **Run All**.', 'Pod zadnjo celico klikni **+ Code**, prilepi recept in pritisni **Shift + Enter**.'])
    D.note('Vsi recepti so bili res zagnani. Za prikaz so potrebne mape datasets, models in slike. Če zvezek ne deluje, pokaži `porocilo.html`.')
    from rezultati import RECEPTI_OPIS
    for i, (key, (title, expect)) in enumerate(RECEPTI_OPIS.items(), 1):
        D.h(f'7.{i} {title}', 2)
        D.code(RECEPTI[key])
        D.p(f'**Kaj pričakovati:** {expect}', M.LEFT)


if __name__ == '__main__':
    D = M.new_doc()
    M.title_page(D, 'Razlaga kode po korakih', '(po domače, za zagovor) in predstavitev v živo')
    M.toc(D)
    for sec in (sec_0, sec_1, sec_2, sec_3, sec_4, sec_5, sec_6, sec_7):
        sec(D)
    M.finish(D, M.HERE / 'Zagovor_koda.docx')
