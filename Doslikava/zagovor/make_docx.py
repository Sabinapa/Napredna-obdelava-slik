"""Zagovor_Doslikava.docx: podrobno gradivo.   Zagon: python zagovor/make_docx.py"""
import docx_orodja as M
import dodatne_slike
from rezultati import (DESET_POGLEJ, FOTO, IZSEK_POGLEJ, NAJSLABSI_POGLEJ, OMEJITVE, PORAZDELITEV_POGLEJ, R, TABELA_DEBELINA, TABELA_EPOHE,
                       TABELA_FOTO, TABELA_PODROBNOSTI, TABELA_TEST, TEST_OPIS, UCENJE_OPIS, UCENJE_POGLEJ)

IMG = M.IMG


def veliko(s):
    return s[0].upper() + s[1:]


def fig(D, name, caption, where=None, width=16):
    D.fig(IMG / name, caption + (f' [v poročilu: {where}]' if where else ' [ni v poročilu, dodatna razlaga]'), width)


QA = [
    ('Kaj je doslikava in kje se uporablja?', 'Zapolnjevanje manjkajočih delov slike glede na okolico. Uporablja se pri obnovi fotografij, odstranjevanju napisov in predmetov ter pri popravljanju napak prenosa.'),
    ('Katere vrste metod poznamo?', 'Difuzijske (barvo širijo od roba v luknjo), metode s krpami (kopirajo podobne dele slike, npr. PatchMatch) in naučene mreže. Tu je uporabljena mreža, za primerjavo pa klasični postopek Telea iz OpenCV.'),
    ('Kakšna je težava navadne konvolucije pri luknjah?', 'Vrednosti v luknji (ničle) obravnava kot pravo barvo. Odziv ob robu luknje je zato odvisen od izmišljene vrednosti, kar povzroča temne robove in neujemanje barv.'),
    ('Zapišite enačbo delne konvolucije.', 'x’ = conv(x · m) · 9 / (s + 1e-8) · m’, kjer je s vsota maske pod jedrom in m’ = 1, če je s > 0, sicer 0.'),
    ('Od kod faktor 9/s?', 'Jedro 3 × 3 pokrije 9 vrednosti, veljavnih pa je samo s. Faktor nadomesti manjkajoči delež vsote. V članku je zapisan kot sum(1)/sum(M).'),
    ('Kaj se zgodi, če je s = 0?', 'Ni nobenega podatka. Rezultat je 0 in piksel ostane neveljaven. Člen 1e-8 prepreči deljenje z nič.'),
    ('Kako se posodablja maska?', 'Piksel postane veljaven, če je pod jedrom vsaj en veljaven. Pri koraku 1 se luknja zoži za en piksel z vsake strani, v globini pa en piksel pomeni več pikslov izvirnika.'),
    ('Kako široko luknjo mreža zapre?', 'Navpični pas širine do 24 pikslov vedno, širšega le na nekaterih položajih, največ do 31. To velja v notranjosti slike. Tik ob levem ali zgornjem robu je meja 8, ob desnem ali spodnjem 15 pikslov, ker podatek pride samo z ene strani. Izmerjeno je s samo masko, saj zapiranje ni odvisno od uteži.'),
    ('Ali je maska odvisna od uteži?', 'Ne. Računa se z nespremenljivim jedrom enic, zato zanjo ne potrebujemo gradienta.'),
    ('Zakaj je jedro enic register_buffer?', 'Spada k modelu in se z njim prenese na grafično kartico, ni pa parameter, zato ga optimizator ne spreminja.'),
    ('Ali faktor pomnožite tudi z odmikom (bias)?', 'Da. V navodilih je s faktorjem pomnožen celoten izhod konvolucije. V članku se odmik prišteje šele po normalizaciji. Kjer so veljavni vsi piksli, je faktor 1 in razlike ni. Ob luknji in robu se odmik poveča, mreža pa se je učila s to različico in se ji prilagodi.'),
    ('Kaj naredi delna konvolucija na robu slike?', 'Piksli zunaj slike niso veljavni, zato je s na robu 6, v kotu pa 4. Rezultat se normalizira enako kot ob luknji. To je stranska korist postopka (partial convolution based padding).'),
    ('Kaj je združena maska in zakaj maksimum?', 'Namesto maske za vsak kanal hranimo eno. Po konkatenaciji je veljavna, če je veljaven vsaj eden od delov. Globoka maska je luknjo že zaprla; z minimumom bi se vrnila luknja iz preskočne povezave.'),
    ('Kaj s tem izgubimo?', 'V članku ima vsak kanal svojo masko in normalizacija loči neveljavne kanale preskočne povezave. Pri eni maski ti kanali štejejo kot veljavni. Mreža se na to lahko prilagodi, račun pa je preprostejši in hitrejši.'),
    ('V čem se mreža razlikuje od tiste v članku?', 'Članek ima 8 stopenj enkoderja, do 512 filtrov in jedra 7, 5 in 3. Tu so štiri stopnje, največ 128 filtrov in samo jedra 3 × 3. Članek ima še dodatne izgube.'),
    ('V čem se razlikuje od mreže U-Net iz vaje 2?', 'Ena konvolucija na blok namesto dveh, korak 2 namesto MaxPool, UpSample namesto ConvTranspose2d, delna konvolucija namesto navadne, na koncu sigmoida in 3 kanali.'),
    ('Zakaj korak 2 namesto MaxPool?', 'Zmanjšanje je del konvolucije in se uči. MaxPool z masko ne zna delati: v luknji bi lahko izbral neveljavno vrednost.'),
    ('Izračunajte izhod konvolucije s korakom 2.', '(256 + 2 · 1 − 3) / 2 + 1 = 128,5, zaokroženo navzdol 128.'),
    ('Izračunajte število parametrov prvega bloka.', 'Konvolucija 3 · 32 · 9 + 32 = 896, BatchNorm 2 · 32 = 64, skupaj 960.'),
    ('Kje je največ parametrov?', 'V enkoderju 4 (147.840) in v dekoderju 3 (147.648), ker imata največ kanalov.'),
    ('Kaj naredi UpSample (nearest)?', 'Vsako vrednost ponovi v kvadratu 2 × 2. Nima parametrov. Za masko je primeren, ker ohrani vrednosti 0 in 1.'),
    ('Zakaj preskočne povezave?', 'Globoki sloji poznajo širšo okolico, plitvi pa podrobnosti. Konkatenacija ohrani oboje.'),
    ('Zakaj na koncu ni BatchNorm in ReLU?', 'Izhod so barve. ReLU bi dovolil vrednosti nad 1, zato je uporabljena sigmoida z izhodom med 0 in 1.'),
    ('Zakaj L1 in ne L2?', 'L2 velike napake kaznuje močneje in vodi k povprečju možnih odgovorov, L1 pa k mediani. Slike z L1 so običajno manj zamegljene.'),
    ('Zakaj izguba samo v luknji?', 'Tako zahtevajo navodila. Znani piksli na koncu pridejo iz izvirnika. Članek uporablja tudi izgubo na znanih pikslih, a z manjšo utežjo.'),
    ('Zakaj je okolica v izhodu mreže drugačnih barv?', 'Izguba je ne omejuje, zato je poljubna. V končni sliki je ne uporabimo.'),
    ('Zakaj je vrednost izgube večja od metrike L1?', 'Števec sešteje tri barvne kanale, imenovalec pa šteje piksle. Izguba je zato trikrat večja od povprečja na kanal. Poleg tega metrika povpreči po slikah, izguba pa po pikslih paketa.'),
    ('Zakaj so doslikani deli gladki?', 'Za teksturo je možnih več pravilnih nadaljevanj. Izguba po pikslih nagradi vrednost na sredini možnih odgovorov (pri L1 mediano). Članek doda perceptual, style in total variation izgube.'),
    ('Kaj sta perceptual in style loss?', 'Primerjata značilke že naučene mreže (VGG-16) namesto pikslov: prva vsebino, druga korelacije med kanali (teksturo). Tu nista uporabljeni.'),
    ('Kako deluje Adam?', 'Za vsako utež hrani drseče povprečje gradienta in njegovega kvadrata ter korak prilagodi posebej.'),
    ('Kaj pomenita epoha in batch pri sproti ustvarjenih podatkih?', 'Epoha je dogovorjeno število slik (1024), batch 32, torej 32 posodobitev uteži na epoho in 32.000 v celotnem učenju.'),
    ('Kako ste preprečili uhajanje podatkov (data leakage)?', 'Učna, validacijska in testna množica uporabljajo ločene fotografije. Model je izbran po validacijski napaki.'),
    ('Zakaj metrike samo v luknjah?', 'Več kot 90 % pikslov je znanih in imajo napako 0. Na celi sliki bi bil rezultat navidezno precej boljši.'),
    ('Kaj merijo L1, PSNR in SSIM?', 'L1 povprečno absolutno napako, PSNR kvadratno napako v decibelih, SSIM podobnost svetlosti, kontrasta in strukture v oknu 7 × 7.'),
    ('Kaj pove standardni odklon?', 'Razpršenost po slikah. Gladke površine so lahke, drobna tekstura je težka.'),
    ('Kako deluje postopek Telea?', 'Luknjo polni od roba proti sredini (fast marching). Novi piksel je uteženo povprečje že znanih sosedov, ki upošteva smer, razdaljo in gradient. Ne uči se.'),
    ('Kaj je mešana natančnost?', 'Konvolucije tečejo v bfloat16, kar je hitreje. Maska, normalizacija in izguba so v float32, ker ima bfloat16 le 2 do 3 zanesljiva desetiška mesta in bi se faktor 9/s ter vsote v izgubi pregrobo zaokrožili.'),
    ('Kako mreža sprejme fotografijo druge velikosti?', 'Ima samo konvolucije. Stranici dopolnimo do večkratnika 8, dodani rob ima masko 0 in zato ne vpliva na rezultat.'),
    ('Kako ste preverili pravilnost kode?', f'S {R["testov"]} avtomatskimi testi. Delna konvolucija je na primer primerjana s počasnim ročno napisanim izračunom po formuli iz navodil.'),
]


def build():
    M.extract_notebook_images(); dodatne_slike.vse()
    D = M.new_doc()
    M.title_page(D, 'Gradivo za zagovor')
    M.toc(D)

    D.h('1 Uvod in cilj naloge', 1)
    D.p('Cilj je izdelati in naučiti zmanjšano mrežo U-Net z delno konvolucijo, ki na slikah 256 × 256 zapolni luknje v obliki debelih črt. '
        'Mreža je vizualno preizkušena na 10 umetnih slikah, statistično pa na 1000.')
    D.h('1.1 Povzetek', 2)
    D.table(['Kaj', 'Vrednost'],
            [['podatki', 'DIV2K: 700 učnih, 100 validacijskih, 100 testnih fotografij'], ['mreža', 'delni konvolucijski U-Net, 427.875 parametrov'],
             ['učenje', f'Adam, 1e-4, batch 32, 1000 epoh × 1024 slik, {R["cas"]}'], ['končni model', f'epoha {R["best"]} (najnižja validacijska napaka)'],
             ['L1 v luknjah', R['l1_std']], ['PSNR v luknjah', R['psnr_std'] + ' dB'], ['SSIM v luknjah', R['ssim_std']]], 'Ključni podatki.', widths=[5, 11])
    D.h('1.2 Kaj je iz profesorjevega primera in kaj je drugače', 2)
    D.table(['Iz primera', 'Drugače ali dodano'],
            [['imena datotek, funkcij in razredov (dataset, neural_network, PartialUNet, nn_train …)', 'vsebina funkcij; primer vsebuje samo klice'],
             ['zgradba mreže in 427.875 parametrov', 'enako, po navodilih'], ['Adam, 1e-4, batch 64, 50 epoh', 'batch 32 in 1000 epoh iz navodil'],
             ['izpis učne napake', 'graf učne in validacijske napake ter PSNR'], ['testne slike iz mape učnih, z opozorilom „TRAIN-TEST SPLIT!!“', 'ločenih 100 fotografij'],
             ['en testni primer', '10 primerov in statistika na 1000 slikah'], ['–', 'primerjava z OpenCV in lastne fotografije']], 'Primerjava s primerom.', widths=[8, 8], size=10)

    D.h('2 Teoretično ozadje', 1)
    D.h('2.1 Doslikava', 2)
    D.p('Klasične metode barvo širijo od roba v luknjo ali kopirajo podobne dele slike. Naučene mreže uporabijo znanje iz velikega števila slik. Prve mreže so luknjo '
        'zapolnile s konstantno vrednostjo in uporabile navadno konvolucijo, zato je bil rezultat odvisen od te izmišljene vrednosti. Liu in sod. (2018) so težavo rešili z delno konvolucijo.')
    D.h('2.2 Delna konvolucija', 2)
    D.eq('s = Σ m (pod jedrom),   m’ = 1, če s > 0, sicer 0')
    D.eq('x’ = conv(x · m) · 9 / (s + 10^{−8}) · m’')
    fig(D, 'dodatna_delna_konvolucija.png', 'Račun za eno okence.', width=13)
    D.p('Normalizacija je potrebna, ker klasična konvolucija predpostavlja, da so veljavne vse vrednosti. Skriti piksli na rezultat ne vplivajo, kar je tudi preverjeno s testom.')
    D.h('2.3 Velikost izhoda', 2)
    D.eq('n_{izhod} = ⌊(n + 2p − k) / s⌋ + 1')
    D.table(['Sloj', 'Račun za n = 256', 'Izhod'], [['k = 3, p = 1, korak 1', '(256 + 2 − 3) / 1 + 1', '256'], ['k = 3, p = 1, korak 2', '⌊(256 + 2 − 3) / 2⌋ + 1', '128'], ['UpSample 2 × (n = 128)', '128 · 2', '256']],
            'Velikosti po slojih.', widths=[7, 6, 3])
    fig(D, 'dodatna_upsample.png', 'UpSample z najbližjim sosedom.', width=6)
    D.h('2.4 Združena maska', 2)
    fig(D, 'dodatna_zdruzena_maska.png', 'Maksimum in minimum dveh mask.', width=12)
    D.p('V članku ima vsak kanal svojo masko. Navodila dovolijo eno samo masko med sloji, ki je računsko cenejša. Uporabljen je maksimum.')
    D.h('2.5 BatchNorm, ReLU in sigmoida', 2)
    D.eq('BN(x) = γ · (x − μ) / √(σ^{2} + ε) + β,   ReLU(x) = max(0, x),   σ(z) = 1 / (1 + e^{−z})')
    D.p('**BatchNorm:** μ in σ² sta povprečje in varianca kanala v paketu, γ in β se učita, ε prepreči deljenje z nič. **ReLU** negativne vrednosti postavi na 0, **sigmoida** pa poljubno število z stisne med 0 in 1.', M.LEFT)
    D.h('2.6 Izguba L1 in optimizator Adam', 2)
    D.eq('L = Σ |izhod − slika| · (1 − m) / (Σ (1 − m) + 10^{−8})')
    D.p('m je maska, zato je 1 − m enako 1 samo v luknji. V števcu je vsota razlik v luknjah, v imenovalcu število njihovih pikslov.', M.LEFT)
    D.eq('m_{t} = β_{1}m + (1 − β_{1})g,   v_{t} = β_{2}v + (1 − β_{2})g^{2},   w ← w − η · m̂ / (√v̂ + ε)')
    D.p('**Adam:** g je gradient (smer, v katero se napaka povečuje), m in v sta drseči povprečji gradienta in njegovega kvadrata, strešica pomeni popravek začetnih vrednosti, β_{1} in β_{2} povesta, kako dolg je spomin, η je hitrost učenja, w pa utež. Tu m ni maska.'.replace('β_{1}', 'β₁').replace('β_{2}', 'β₂'), M.LEFT)
    D.h('2.7 Metrike', 2)
    D.eq('PSNR = 10 · log_{10}(1 / MSE)')
    D.p('MSE je povprečni kvadrat razlike barv. Vrednost 1 v števcu je največja možna vrednost piksla. Tipična napaka 0,05 pomeni 26 dB, napaka 0,10 pa 20 dB (graf je v Zagovor_preprosto.docx).', M.LEFT)
    D.eq('SSIM = (2μ_{x}μ_{y} + c_{1})(2σ_{xy} + c_{2}) / ((μ_{x}^{2} + μ_{y}^{2} + c_{1})(σ_{x}^{2} + σ_{y}^{2} + c_{2}))')
    D.p('V oknu 7 × 7 je μ povprečje (svetlost), σ² varianca (kontrast) in σ z indeksom xy kovarianca (ujemanje strukture) obeh slik x in y. c₁ in c₂ sta majhni konstanti, ki preprečita deljenje z nič.', M.LEFT)

    D.h('3 Priprava podatkov', 1)
    fig(D, 'nb_03_0.jpg', 'Primeri fotografij DIV2K.', 'poglavje 1')
    D.p('Zadnjih 100 od 800 učnih fotografij je odloženih za test, 100 validacijskih služi za izbiro modela. Maska je lomljena črta skozi 3 do 6 naključnih točk.')
    D.table(['debelina črte', 'delež luknje', 'primeri z nezapolnjenim delom'], TABELA_DEBELINA, 'Izbira debeline črte (2000 mask).', widths=[5, 5, 6])
    fig(D, 'nb_11_0.jpg', 'Izvorna slika, maskirana slika in maska.', 'poglavje 2.4')

    D.h('4 Implementacija mreže', 1)
    fig(D, 'arhitektura.png', 'Arhitektura iz navodil.')
    D.table(['Del', 'Kanali', 'Izhod', 'Parametri'],
            [['enkoder 1', '3 → 32', '32 × 256 × 256', '960'], ['enkoder 2', '32 → 64', '64 × 128 × 128', '18.624'], ['enkoder 3', '64 → 128', '128 × 64 × 64', '74.112'],
             ['enkoder 4', '128 → 128', '128 × 32 × 32', '147.840'], ['dekoder 3', '256 → 64', '64 × 64 × 64', '147.648'], ['dekoder 2', '128 → 32', '32 × 128 × 128', '36.960'],
             ['izhod', '64 → 3', '3 × 256 × 256', '1.731'], ['skupaj', '', '', '427.875']], 'Število parametrov po delih.', widths=[4, 4, 4.5, 3.5], bold_last=True)
    for name in ('PartialConv2d.forward', 'up_and_concat', 'PartialUNet.forward'):
        D.code(M.code_of('neural_network.py', name))
    fig(D, 'nb_15_0.jpg', 'Preizkus delne konvolucije na majhnem primeru.', 'poglavje 3.1')
    fig(D, 'nb_20_0.jpg', 'Zapiranje luknje po slojih.', 'poglavje 3.3')
    D.p('Vsa koda je po korakih razložena v dokumentu Zagovor_koda.docx.')

    D.h('5 Učenje', 1)
    D.table(['Parameter', 'Vrednost'],
            [['optimizator', 'Adam'], ['hitrost učenja', '0,0001, stalna'], ['izguba', 'L1 v luknjah'], ['epohe', '1000'], ['batch', '32'], ['učne slike na epoho', '1024 novih'],
             ['validacijske slike', '256 stalnih'], ['velikost', '256 × 256'], ['računanje', 'mešana natančnost na grafični kartici'], ['čas', R['cas']]], 'Parametri učenja.', widths=[6, 10])
    fig(D, 'nb_26_0.jpg', 'Potek učenja.', 'poglavje 4.2')
    D.p('**Razlaga:** ' + veliko(UCENJE_POGLEJ), M.LEFT)
    D.table(['epoha', 'učna napaka', 'val. napaka', 'učni PSNR', 'val. PSNR'], TABELA_EPOHE, 'Vrednosti med učenjem.', widths=[3, 3.3, 3.3, 3.2, 3.2])
    D.bullets(UCENJE_OPIS)

    D.h('6 Rezultati', 1)
    D.h('6.1 Deset umetnih slik', 2)
    fig(D, 'nb_28_0.jpg', 'Testne slike 1–5. ' + veliko(DESET_POGLEJ[0]), 'poglavje 5.1', 15)
    fig(D, 'nb_28_1.jpg', 'Testne slike 6–10. ' + veliko(DESET_POGLEJ[1]), 'poglavje 5.1', 15)
    D.h('6.2 Tisoč umetnih slik', 2)
    D.table(['Metoda', 'L1', 'PSNR [dB]', 'SSIM'], TABELA_TEST, 'Povprečje ± standardni odklon na 1000 slikah, samo luknje.', widths=[5, 4, 3.5, 3.5], size=10)
    D.bullets(TEST_OPIS)
    fig(D, 'nb_33_0.jpg', 'Porazdelitev metrik. ' + veliko(PORAZDELITEV_POGLEJ), 'poglavje 5.3')
    D.table(['drobne podrobnosti ob luknji', 'mreža PSNR [dB]', 'OpenCV PSNR [dB]'], TABELA_PODROBNOSTI, 'PSNR glede na količino podrobnosti (vsaka skupina je četrtina slik).', widths=[6, 5, 5])
    fig(D, 'nb_35_0.jpg', 'Trije najslabši primeri. ' + veliko(NAJSLABSI_POGLEJ), 'poglavje 5.4', 15)
    D.h('6.3 Lastne fotografije', 2)
    for f in FOTO:
        fig(D, f['slika'], f['naslov'], 'poglavje 6')
        D.p(f['razlaga'], M.LEFT)
    fig(D, 'nb_39_0.jpg', 'Povečani izseki. ' + veliko(IZSEK_POGLEJ), 'poglavje 6')
    D.table(['fotografija', 'L1', 'PSNR [dB]', 'SSIM', 'OpenCV PSNR', 'OpenCV SSIM'], TABELA_FOTO, 'Metrike v luknjah na lastnih slikah.', widths=[4.5, 2.2, 2.3, 2.2, 2.4, 2.4], size=10)

    D.h('7 Omejitve in izboljšave', 1)
    D.bullets(OMEJITVE)

    D.h('8 Možna vprašanja z odgovori', 1)
    D.p(f'Spodaj je {len(QA)} vprašanj. Odgovore povej s svojimi besedami.')
    M.qa(D, QA)

    D.h('9 Slovarček', 1)
    D.table(['Slovensko', 'Angleško'], [list(x) for x in [
        ('doslikava', 'inpainting'), ('luknja', 'hole'), ('maska', 'mask'), ('delna konvolucija', 'partial convolution'), ('združena maska', 'merged mask'), ('korak', 'stride'),
        ('preskočna povezava', 'skip connection'), ('enkoder / dekoder', 'encoder / decoder'), ('povečanje slike', 'upsampling'), ('najbližji sosed', 'nearest neighbour'),
        ('paketna normalizacija', 'batch normalization'), ('receptivno polje', 'receptive field'), ('izguba, napaka', 'loss'), ('hitrost učenja', 'learning rate'), ('paket', 'batch'),
        ('razmerje med signalom in šumom', 'peak signal-to-noise ratio (PSNR)'), ('strukturna podobnost', 'structural similarity (SSIM)'), ('prekomerno prileganje', 'overfitting'),
        ('uhajanje podatkov', 'data leakage'), ('mešana natančnost', 'mixed precision')]], 'Slovarček pojmov.', widths=[8, 8])
    M.finish(D, M.HERE / 'Zagovor_Doslikava.docx')


if __name__ == '__main__':
    build()
