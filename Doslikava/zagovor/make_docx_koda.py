"""Zagovor_koda.docx: razlaga kode po korakih, po domače, in predstavitev v živo.

Zagon:  python zagovor/make_docx_koda.py      (koda se prebere neposredno iz .py datotek)
"""
import docx_orodja as M
from recepti import RECEPTI
from rezultati import RECEPTI_OPIS

DS, NN, TR, HE = 'dataset.py', 'neural_network.py', 'train.py', 'helper.py'


def block(D, title, src, explain, where=None, primer=None):
    D.h(title, 2)
    if where:
        D.p(f'**Kje v poročilu:** {where}', M.LEFT)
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
            [[DS, 'fotografije, naključne maske, generator primerov', '1, 2'],
             [NN, 'delna konvolucija, mreža, izguba, učenje, uporaba na fotografiji', '3, 4, 6'],
             [TR, 'nastavitve in zagon celotnega učenja', '4'],
             [HE, 'metrike L1, PSNR, SSIM in metode za primerjavo', '5'],
             ['porocilo.ipynb', 'poročilo: kliče zgornje funkcije, nariše slike in tabele', '6, 7'],
             ['models/*.pt', 'shranjene naučene mreže (uteži)', '4, 7']],
            'Datoteke naloge.', widths=[4, 9.5, 2.5])
    D.table(['v kodi', 'pomeni'],
            [['def ime(...):', 'začetek funkcije: „recept“, ki ga pokličemo z imenom'],
             ['class Ime:', 'načrt za objekt, npr. mrežo; združuje uteži in funkcije'],
             ['self.', '„moj“: podatek, ki pripada temu objektu'],
             ['np. / cv2. / torch. / F.', 'knjižnice NumPy (tabele), OpenCV (slike), PyTorch (mreže in njene funkcije)'],
             ['rng', 'generator naključnih števil'],
             ['tenzor', 'večdimenzionalna tabela, npr. (32, 3, 256, 256) = 32 slik, 3 barvni kanali, 256 × 256'],
             ['mask', 'maska: 1 = piksel poznamo, 0 = luknja'],
             ['1 - mask', 'obrnjena maska: 1 v luknji, 0 drugje'],
             ['batch', 'paket slik, ki jih mreža obdela hkrati (pri nas 32)']],
            'Slovarček za branje kode.', widths=[4.5, 11.5], size=10)


def sec_1(D):
    D.h('1 Fotografije DIV2K – dataset.py', 1)
    block(D, 'find_div2k – kje je zbirka', M.code_of(DS, 'find_div2k'),
          ['Pogleda, ali je zbirka v mapi te vaje. Če je ni, uporabi kopijo iz vaje 2, da je ni treba imeti dvakrat.'])
    block(D, 'load_dataset – priprava fotografij', M.code_of(DS, 'load_dataset'),
          ['Poišče vse slike v mapi in jih uredi po imenu. Z `start` in `stop` vzame samo del, npr. prvih 700.',
           'Velike slike PNG se odpirajo počasno. Zato jih enkrat odpre in shrani v hitrejši obliki `.npy` (mapa cache).',
           'Vrne **poti** do datotek in ne samih slik, ker bi bilo vseh slik za več GB pomnilnika.'], 'poglavje 1',
          'ime `load_dataset(pot)`. Dodana sta start in stop, da učne in testne fotografije ločimo. V primeru je pri testni '
          'množici opozorilo „TRAIN-TEST SPLIT!!“, ker sta obe brali isto mapo.')
    block(D, 'random_crop – naključen izrez', M.code_of(DS, 'random_crop'),
          ['`mmap_mode` pomeni: z diska preberi samo tisti del slike, ki ga potrebuješ.',
           'Naključno izbere zgornji levi kot in izreže želeno velikost (256 × 256).'])


def sec_2(D):
    D.h('2 Maska in generator primerov – dataset.py', 1)
    block(D, 'random_mask – naključne debele črte', M.code_of(DS, 'random_mask'),
          ['`np.ones` naredi sliko samih enic: na začetku poznamo vse piksle.',
           'Izbere 3 do 6 naključnih točk in debelino od 6 do 12 pikslov.',
           '`zip(points[:-1], points[1:])` da pare sosednjih točk: prva in druga, druga in tretja …',
           '`cv2.line(..., 0, thickness)` med njima nariše debelo črto z vrednostjo **0**, torej luknjo.'], 'poglavji 2.1 in 2.2',
          'videz mask (povezane debele črte). Kode za risanje v primeru ni.')
    block(D, 'apply_mask – slika z luknjami', M.code_of(DS, 'apply_mask'),
          ['Množenje z 1 piksel ohrani, množenje z 0 ga spremeni v črnega.',
           '`np.newaxis` masko razširi, da velja za vse tri barvne kanale.'])
    block(D, '__getitem__ – en primer', M.code_of(DS, 'InpaintingDataset.__getitem__'),
          ['Številka primera določi vsa naključna števila, zato je ista številka vedno isti primer.',
           '**1.** izreže sliko, **2.** naredi masko in maskirano sliko, **3.** deli z 255 in prestavi kanale na prvo mesto.',
           '`unsqueeze(0)` maski doda dimenzijo za kanal: iz (256, 256) nastane (1, 256, 256).',
           'Vrne troje: izvorno sliko, maskirano sliko in masko.'], 'poglavje 2.1',
          'klic `data_generator(slike, velikost, število)` in vrstni red `slika, maskirana, maska`.')


def sec_3(D):
    D.h('3 Mreža z delno konvolucijo – neural_network.py', 1)
    names = 'imena razredov (PartialConv2d, PartialBlock, PartialUNet) in število parametrov 427.875, ki se vidijo v izpisu torchinfo. Kode razredov v primeru ni, narejena je po navodilih.'
    block(D, 'PartialConv2d – srce naloge', M.code_of(NN, 'PartialConv2d'),
          ['**To je najpomembnejši del, znaj ga razložiti.** Funkcija dobi sliko `x` in masko `mask`.',
           '`self.conv(x * mask)`: najprej luknje postavi na 0, nato naredi navadno konvolucijo.',
           '`mask_sum`: okence iz samih enic sešteje masko. Rezultat je število znanih pikslov pod okencem, od 0 do 9.',
           '`mask_new`: če je znan vsaj eden, je piksel od zdaj veljaven. Luknja se zoži.',
           '`scale`: če je znanih samo 5 od 9, rezultat pomnoži z 9/5, da ni prenizek. V luknji je 0.',
           '`1e-8` prepreči deljenje z nič. `numel()` je število elementov jedra, torej 9.',
           '`register_buffer` pomeni: to so števila, ki spadajo k mreži, a se **ne učijo**. `no_grad` pove isto za račun maske.',
           'Množenje z `mask_new` je v navodilih na koncu, tukaj je pri `scale`. Rezultat je enak, le da v luknji ne računamo z ogromnim številom.'],
          'poglavje 3.1', names)
    block(D, 'PartialBlock', M.code_of(NN, 'PartialBlock'),
          ['Delna konvolucija, nato BatchNorm (uravna številke) in ReLU (negativne postavi na 0). Maska gre samo skozi konvolucijo.'])
    block(D, 'up_and_concat – povečaj in združi', M.code_of(NN, 'up_and_concat'),
          ['`F.interpolate(..., scale_factor=2)` je UpSample: vsak piksel se ponovi v kvadratu 2 × 2. Nič se ne uči.',
           '`torch.cat` zloži povečano sliko in shranjeno sliko iz enkoderja, zato se kanali seštejejo.',
           '`torch.maximum`: piksel je veljaven, če je veljaven v vsaj eni od obeh mask. To je **združena (merged) maska**, ki jo dovolijo navodila.'],
          'poglavje 3.2')
    block(D, 'PartialUNet – cela mreža', M.code_of(NN, 'PartialUNet'),
          ['Štirje bloki navzdol, dva navzgor in izhodna delna konvolucija s 3 kanali (rdeča, zelena, modra).',
           '`x1, x2, x3` so shranjene slike za preskočne povezave, `m1, m2, m3` njihove maske.',
           '`128 + 128` pomeni: 128 kanalov iz globine in 128 iz povezave.',
           '`torch.sigmoid` na koncu stisne vrednosti med 0 in 1, da so veljavne barve.',
           'Zvezdica v `self.dec3(*up_and_concat(...))` samo preda oba rezultata (sliko in masko) naprej.'],
          'poglavje 3.2', 'klic `pred, _ = model(masked, mask)`: mreža vrne sliko in masko.')


def sec_4(D):
    D.h('4 Učenje – loss_fn, nn_train in train.py', 1)
    block(D, 'Nastavitve', M.lines_of(TR, 'IMG_SIZE = 256', 'VAL_SEED = 1'),
          ['Vse nastavitve učenja so na enem mestu. `LR` je hitrost učenja.'], 'poglavje 4.1',
          'Adam in hitrost 1e-4. Primer ima batch 64 in 50 epoh, tu sta batch 32 in 1000 epoh iz navodil.')
    block(D, 'loss_fn – kaj je napaka', M.code_of(NN, 'loss_fn'),
          ['`hole` je 1 v luknji in 0 drugje. Množenje z njim izbriše napake na znanih pikslih.',
           'Sešteje razlike v luknji in jih deli s številom pikslov luknje. To je L1.',
           'Funkcija je enaka kot v navodilih.'], 'poglavje 4.1')
    block(D, 'hole_psnr – natančnost med učenjem', M.code_of(NN, 'hole_psnr'),
          ['Povprečno kvadratno napako v luknji pretvori v decibele. Več je bolje.'])
    block(D, 'EpochSampler – vsako epoho nove slike', M.code_of(TR, 'EpochSampler'),
          ['V prvi epohi da številke 0–1023, v drugi 1024–2047 in tako naprej. Druga številka pomeni drug primer.',
           'Mreža zato nikoli ne vidi istega primera dvakrat.'])
    block(D, 'nn_train – en korak učenja', M.code_of(NN, 'nn_train', 'model.train()', 'n += len(image)'),
          ['Slike in maske prenese na grafično kartico.',
           '`zero_grad` pobriše stare popravke, `_forward` da napoved in napako.',
           '`backward` ugotovi, v katero smer popraviti vsako utež, `step` jih popravi.'], 'poglavje 4.1',
          'klic `nn_train(model, train_data_loader, epochs, optimizer, history)`. Dodani so validacija, PSNR in shranjevanje.')
    block(D, '_forward – napoved in napaka', M.code_of(NN, '_forward'),
          ['`autocast` omogoča hitrejše računanje z manj natančnimi števili (bfloat16). Napaka se izračuna v običajni natančnosti.'])
    block(D, 'validate – preverjanje po vsaki epohi', M.code_of(NN, 'validate'),
          ['`torch.no_grad()` in `model.eval()`: mreža tu samo odgovarja, **ne uči se**.',
           'Na 256 slikah iz drugih fotografij izmeri napako in PSNR.'])
    block(D, 'Shranjevanje modela', M.code_of(NN, 'nn_train', 'done = epoch + 1', 'save_checkpoint'),
          ['`model_best.pt` se shrani vedno, ko je validacijska napaka najnižja doslej.',
           'Po 50, 100, 300, 500 in 1000 epohah se shrani še ločena kopija za primerjavo.',
           '`checkpoint.pt` vsebuje vse, da se lahko učenje po prekinitvi nadaljuje.'])


def sec_5(D):
    D.h('5 Ocenjevanje – helper.py', 1)
    block(D, 'composite – končna slika', M.code_of(HE, 'composite'),
          ['Kjer je maska 1, vzame izvirno sliko. Kjer je 0, vzame izhod mreže.',
           'Mreža se je učila samo za luknje, zato drugih njenih pikslov ne potrebujemo.'])
    block(D, 'Metrike L1, PSNR in SSIM',
          '\n\n\n'.join(M.code_of(HE, n) for n in ('_hole_diff', 'calculate_l1', 'calculate_psnr', 'calculate_ssim')),
          ['`[mask < 0.5]` izbere samo piksle lukenj.',
           '**L1:** povprečna razlika barv. **PSNR:** ista ideja s kvadrati, v decibelih. **SSIM:** podobnost strukture v okolici piksla.',
           'SSIM iz knjižnice scikit-image vrne oceno za vsak piksel (`full=True`), mi povprečimo samo luknje.'], 'poglavje 5.2')
    block(D, 'evaluate – vseh 1000 slik', M.code_of(HE, 'evaluate'),
          ['Doslika slike v paketih, metrike pa izračuna za **vsako sliko posebej**, da lahko poročamo povprečje in standardni odklon.',
           '`method` je lahko mreža, OpenCV ali povprečna barva. Vse tri ocenimo na povsem enak način.'], 'poglavje 5.3')
    block(D, 'inpaint_opencv in mean_color_method – primerjava', M.code_of(HE, 'inpaint_opencv') + '\n\n\n' + M.code_of(HE, 'mean_color_method'),
          ['OpenCV potrebuje obrnjeno masko (luknja = 1). Postopek Telea luknjo polni od roba proti sredini, brez učenja.',
           'Povprečna barva je najpreprostejša možna rešitev. Če je mreža ne bi premagala, se ni naučila ničesar.'])


def sec_6(D):
    D.h('6 Uporaba na fotografiji – inpaint', 1)
    block(D, 'inpaint', M.code_of(NN, 'inpaint'),
          ['Sprejme fotografijo poljubne velikosti in masko.',
           '`-w % 8` izračuna, koliko stolpcev manjka do večkratnika 8, ker mreža sliko trikrat razpolovi.',
           'Dodani rob ima masko 0, zato ga delna konvolucija ne upošteva.',
           'Vrne surov izhod mreže in končno sliko.'], 'poglavje 6',
          'prikaz štirih slik v vrsti (izvorna, maskirana, maska, izhod). Doslikava fotografij poljubne velikosti je dodana.')


def sec_7(D):
    D.h('7 Predstavitev v živo', 1)
    D.p('Recepte kopiraš v **novo celico na koncu poročila**. Pred tem enkrat zaženi vse celice (**Run All**). Mreže ni treba '
        'znova učiti, ker je shranjena.')
    D.numbered(['Odpri `porocilo.ipynb` iz mape Doslikava in izberi okolje `.venv`.',
                'Klikni **Run All**.', 'Pod zadnjo celico klikni **+ Code**, prilepi recept in pritisni **Shift + Enter**.'])
    D.note('Vsi recepti so bili res zagnani. Za prikaz so potrebne zbirka DIV2K (lahko iz vaje 2) ter mapi models in slike. Če zvezek ne deluje, pokaži `porocilo.html`.')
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
