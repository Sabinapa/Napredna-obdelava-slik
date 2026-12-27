"""Zagovor_Semanticna_segmentacija.docx: podrobno gradivo.   Zagon: python zagovor/make_docx.py"""
import docx_orodja as M
import dodatne_slike
from rezultati import FOTO, OMEJITVE, PRIMERJAVA_OPIS, R, TABELA_PRIMERJAVA, TABELA_EPOHE, TABELA_KONTRAST, TABELA_TEST, TEST_OPIS, TEST_POGLEJ, UCENJE_OPIS, UCENJE_POGLEJ

IMG = M.IMG


def veliko(s):
    return s[0].upper() + s[1:]


def fig(D, name, caption, where=None, width=16):
    D.fig(IMG / name, caption + (f' [v poročilu: {where}]' if where else ' [ni v poročilu, dodatna razlaga]'), width)


QA = [
    ('Kaj je semantična segmentacija in v čem se razlikuje od detekcije?', 'Vsakemu pikslu določi razred. Detekcija vrne pravokotnike okoli objektov. Segmentacija primerkov (instance) bi ločila še posamezne črke, semantična pa vse črke združi v en razred.'),
    ('Kakšna je razlika med FCN in U-Net?', 'FCN (Long in sod.) je klasifikacijsko mrežo spremenil v polno konvolucijsko in zmanjšane napovedi povečal, informacije iz zgodnejših slojev pa sešteje. U-Net ima simetrično pot navzgor z veliko kanali in zgodnje značilke konkatenira.'),
    ('V čem se naša mreža razlikuje od izvornega U-Net?', 'Tri namesto štirih zmanjšanj, 32–256 filtrov namesto 64–1024, padding 1 (v članku konvolucije brez paddinga, zato obrezovanje povezav), dodan BatchNorm in en izhodni kanal.'),
    ('Priložena slika „izvorne arhitekture“ ima 32–1024 filtrov. Je to izvirni članek?', 'Ne povsem. Slika prikazuje različico U-Net za gozd in plantaže z vhodom 256 × 256 in filtri od 32 do 1024. Članek Ronnebergerja ima vhod 572 × 572 in filtre od 64 do 1024. Načelo je enako.'),
    ('Zakaj konkatenacija in ne seštevanje?', 'Ohrani obe skupini značilk, naslednja konvolucija se nauči njune kombinacije. Cena je dvakrat več vhodnih kanalov.'),
    ('Zakaj preskočno povezavo vzamemo pred MaxPool?', 'Ker ima takrat še polno ločljivost trenutnega nivoja in se velikost ujema z izhodom ConvTranspose2d.'),
    ('Kako iz velikosti 32 × 32 dobimo 64 × 64?', 'ConvTranspose2d z jedrom 2 in korakom 2: (32 − 1) · 2 + 2 = 64. Vsak vhodni piksel z naučenimi utežmi razširi v kvadrat 2 × 2.'),
    ('Zakaj padding 1?', 'Izhod konvolucije: (n + 2p − k) / s + 1. Pri k = 3, s = 1, p = 1 je to n, torej se velikost ohrani.'),
    ('Kaj je receptivno polje naše mreže?', 'Območje vhoda, ki vpliva na en izhodni piksel. Celotna širina je 92 ali 100 pikslov, odvisno od položaja piksla glede na mrežo MaxPool. Pri zelo velikih črkah mreža zato ne vidi cele črke.'),
    ('Koliko parametrov ima mreža in kje jih je največ?', '1.927.009. Največ jih je na dnu (885.760) in v bloku Up 3 (574.080).'),
    ('Izračunajte število parametrov prve konvolucije.', '3 vhodni kanali · 32 filtrov · 3 · 3 = 864. Odmika ni (bias = False), ker ga ima BatchNorm.'),
    ('Kaj dela BatchNorm in zakaj eval()?', 'Med učenjem vsak kanal normalizira s povprečjem in varianco paketa, nato uporabi naučeno skalo in odmik. Pri uporabi vzame med učenjem zbrana povprečja. Brez eval() bi bil rezultat odvisen od drugih slik v paketu.'),
    ('Zakaj ReLU?', 'Doda nelinearnost. Zaporedje samih konvolucij bi bilo enakovredno eni linearni operaciji. Je hiter in za pozitivne vrednosti ne duši gradienta.'),
    ('Katere tri možnosti za zadnji sloj omenjajo navodila?', '1) 2 kanala, softmax in Cross-Entropy. 2) 1 kanal, sigmoida in BCE. 3) 1 kanal in BCE with Logits. Uporabljena je tretja.'),
    ('Zakaj je BCEWithLogits numerično stabilnejši?', 'Pri velikem logitu se sigmoida zaokroži na 1 in log(1 − p) postane log(0). Skupna oblika max(z, 0) − z·y + ln(1 + e^{−|z|}) se temu izogne.'),
    ('Ali je softmax z dvema kanaloma enak sigmoidi?', 'Da: softmax za razred 1 je sigmoida razlike z1 − z0. En kanal pomeni manj odvečnih parametrov.'),
    ('Kako deluje Adam?', 'Za vsako utež hrani drseče povprečje gradienta in njegovega kvadrata ter korak prilagodi posebej. Zato je manj občutljiv na izbiro hitrosti učenja kot navadni SGD.'),
    ('Kaj pomenita epoha in batch pri sproti ustvarjenih podatkih?', 'Epoha je dogovorjeno število slik (1024), ne prehod čez končno zbirko. Batch je 32 slik, torej 32 posodobitev uteži na epoho.'),
    ('Zakaj so učne slike vsako epoho nove?', 'Raznolikost zmanjša prekomerno prileganje. V 1000 epohah nastane 1.024.000 različnih slik.'),
    ('Zakaj so validacijske slike vedno iste?', 'Da je sprememba validacijske napake posledica uteži in ne drugih slik.'),
    ('Kako ste preprečili uhajanje podatkov (data leakage)?', 'Učna, validacijska in testna množica uporabljajo ločene fotografije. Končni model je izbran po validacijski napaki, testne slike pa so uporabljene šele za oceno.'),
    ('Zakaj linearna interpolacija po maski?', 'Ohrani mehke robove (anti-aliasing), kakršni so na pravih fotografijah.'),
    ('Ciljna maska je binarna, mehka maska pa ne. Zakaj?', 'Navodila zahtevajo vrednosti 1 za besedilo in 0 za ozadje. Robni piksel dobi 1, če ga črka pokrije vsaj približno polovico. Mehka maska je uporabljena samo za sestavljanje slike.'),
    ('Izpeljite mejo skaliranja 0,707.', 'Kot izreza je od središča oddaljen 128 · √2 = 181 pikslov. Pred skaliranjem s faktorjem s je ta razdalja 181 / s in mora biti največ 256. Sledi s ≥ 0,707.'),
    ('Zakaj sta zrcaljenje in velika rotacija redka?', 'Navodila zahtevajo raznolikost, na fotografijah pa je besedilo večinoma pokončno in nezrcaljeno. Verjetnosti sta zato 10 % in 15 %.'),
    ('Zakaj so nekatere učne slike brez besedila?', 'V 5 % primerov. Mreža se nauči, da je pravilen odgovor lahko tudi povsem črna maska.'),
    ('Zapišite IoU in Dice s TP, FP in FN.', 'IoU = TP / (TP + FP + FN). Dice = 2TP / (2TP + FP + FN), kar je enako meri F1.'),
    ('Zakaj natančnost pikslov ni dovolj?', f'Razreda sta neuravnotežena. Napoved „vse je ozadje“ ima približno {R["ozadje"]} natančnost in IoU 0.'),
    ('Kako bi ukrepali pri neuravnoteženih razredih?', 'Z večjo utežjo razreda besedilo (pos_weight v BCEWithLogitsLoss), z Dice loss ali njuno vsoto. Tu to ni bilo potrebno.'),
    ('Kaj pove standardni odklon rezultata?', 'Razpršenost po slikah. Porazdelitev je nesimetrična: večina slik ima visok IoU, nekaj težkih pa zelo nizek.'),
    ('Povprečje Dice ni enako Dice iz povprečnega IoU. Zakaj?', 'Zveza Dice = 2·IoU / (1 + IoU) velja za posamezno sliko. Je nelinearna, zato za povprečja ne velja natančno.'),
    ('Kaj je domenski razkorak?', 'Razlika med umetnimi učnimi slikami in pravimi fotografijami: perspektiva, sence, obrobe črk, drobni napisi, znaki, ki jih v učnih slikah ni.'),
    ('Kaj je bližnjica pri učenju (shortcut learning)?', 'Mreža najde lažje pravilo, ki na učnih slikah deluje, v resnici pa ne. Pri prvem učenju je bila to najverjetneje podobna ostrina vseh umetno dodanih črk. Učinki kamere to pravilo pokvarijo, zato mora uporabiti obliko črk.'),
    ('Ali učinki kamere spremenijo tudi masko?', 'Ne. Pikslov ne premikajo, zato položaj besedila ostane enak.'),
    ('Ali ste fotografije uporabili pri razvoju?', 'Da, na njih se je pokazala slabost prvega modela in po njih je bila izbrana dopolnitev generatorja. Za učenje niso bile uporabljene. Prikaz na njih zato ni povsem neodvisen test.'),
    ('Kako mreža sprejme fotografijo druge velikosti?', 'Ima samo konvolucije. Stranici dopolnimo z zrcaljenjem na večkratnik 8, ker sliko trikrat razpolovi, dodani rob pa na koncu odrežemo.'),
    ('Kaj je mešana natančnost?', 'Konvolucije računamo v float16, občutljive dele v float32. GradScaler izgubo začasno poveča, da se majhni gradienti ne zaokrožijo na 0.'),
    ('Kako ste preverili pravilnost kode?', 'S 55 avtomatskimi testi: ujemanje maske in slike, brez robnih pikslov, zgradba mreže, ročno izračunani IoU in Dice, nadaljevanje učenja.'),
]


def build():
    M.extract_notebook_images(); dodatne_slike.vse()
    D = M.new_doc()
    M.title_page(D, 'Gradivo za zagovor')
    M.toc(D)

    D.h('1 Uvod in cilj naloge', 1)
    D.p('Cilj je izdelati in naučiti konvolucijsko mrežo po zgledu U-Net, ki na barvni sliki 256 × 256 označi piksle besedila. Mreža se uči '
        'na umetno generiranih slikah, ovrednotena je na 1000 takih slikah in prikazana na treh fotografijah.')
    D.h('1.1 Povzetek', 2)
    D.table(['Kaj', 'Vrednost'],
            [['podatki', 'DIV2K: 700 učnih, 100 validacijskih, 100 testnih fotografij'], ['mreža', 'U-Net 32–64–128–256, 1.927.009 parametrov'],
             ['učenje', f'Adam, 1e-4, batch 32, 1000 epoh × 1024 slik, {R["cas"]}'], ['končni model', f'epoha {R["best"]} (najnižja validacijska napaka)'],
             ['IoU na 1000 slikah', R['iou_std']], ['Dice na 1000 slikah', R['dice_std']]], 'Ključni podatki.', widths=[5, 11])
    D.h('1.2 Kaj je iz profesorjevega primera in kaj je drugače', 2)
    D.table(['Iz primera', 'Drugače ali dodano'],
            [['imena datotek, funkcij in razredov (dataset, neural_network, helper, UNet, nn_train, calculate_iou …)', 'vsebina funkcij; primer vsebuje samo klice'],
             ['mreža s 1 izhodnim kanalom in BCEWithLogitsLoss', 'enako, po shemi iz navodil'],
             ['Adam, hitrost učenja 1e-5, prikazanih 10 epoh', 'hitrost 1e-4 iz navodil, prikazanih vseh 1000 epoh'],
             ['graf učne in validacijske napake', 'še natančnost (zahtevajo jo navodila) in IoU'],
             ['testne slike iz mape učnih, z opozorilom „TRAIN-TEST SPLIT!!“', 'ločenih 100 fotografij'],
             ['modeli po 300, 880 in 1000 epohah', 'po 100, 300, 500, 1000 in najboljši po validaciji'],
             ['ena fotografija', 'tri fotografije in dodatna grafika, z označenim besedilom']], 'Primerjava s primerom.', widths=[8, 8], size=10)

    D.h('2 Teoretično ozadje', 1)
    D.h('2.1 Od klasifikacije do segmentacije', 2)
    D.p('Klasifikacijska mreža celotni sliki priredi en razred, semantična segmentacija pa razred vsakemu pikslu. Mreža **FCN** (Long, Shelhamer, Darrell) je '
        'polno povezane sloje nadomestila s konvolucijami, zato sprejme poljubno velikost in vrne karto napovedi. **U-Net** (Ronneberger, Fischer, Brox) '
        'je dodal simetrično pot navzgor in konkatenacijo značilk iz poti navzdol, zato natančneje določi robove.')
    fig(D, 'arhitektura_izvorna.png', 'Izvorna arhitektura, priložena navodilom.', width=14)
    D.h('2.2 Konvolucija in velikost izhoda', 2)
    D.p('Konvolucijski sloj z drsečim jedrom računa utežene vsote okolice. Velikost izhoda pri vhodu n, jedru k, paddingu p in koraku s:')
    D.eq('n_{izhod} = (n + 2p − k) / s + 1')
    D.table(['Sloj', 'Račun za n = 256', 'Izhod'],
            [['Conv 3 × 3, p = 1, s = 1', '(256 + 2 − 3) / 1 + 1', '256'], ['MaxPool 2 × 2, s = 2', '(256 − 2) / 2 + 1', '128'],
             ['ConvTranspose 2 × 2, s = 2 (n = 128)', '(128 − 1) · 2 + 2', '256']], 'Velikosti po slojih.', widths=[7, 6, 3])
    fig(D, 'dodatna_maxpool.png', 'MaxPool 2 × 2 ohrani največjo vrednost.', width=9)
    D.h('2.3 BatchNorm in ReLU', 2)
    D.eq('BN(x) = γ · (x − μ) / √(σ^{2} + ε) + β          ReLU(x) = max(0, x)')
    D.p('BatchNorm normalizira vsak kanal, γ in β sta naučljiva. Zato konvolucija ne potrebuje odmika. ReLU doda nelinearnost.')
    D.h('2.4 Preskočne povezave in receptivno polje', 2)
    D.p('Z globino se receptivno polje veča, ločljivost pa pada. Globoki sloji vedo, **kaj** je na sliki, plitvi pa natančno, **kje**. Preskočna povezava obe '
        'informaciji združi. Receptivno polje naše mreže je široko 92 ali 100 pikslov, odvisno od položaja izhodnega piksla. Že na dnu mreže en piksel vidi 68 × 68 pikslov vhoda, bloki Up pa to še razširijo.')
    D.h('2.5 Sigmoida in binarna križna entropija', 2)
    D.eq('σ(z) = 1 / (1 + e^{−z})          BCE = −[ y · ln p + (1 − y) · ln(1 − p) ]')
    fig(D, 'dodatna_sigmoida.png', 'Sigmoida in kazen za piksel, ki je besedilo.', width=14)
    D.p('BCEWithLogitsLoss sigmoido in logaritem združi v stabilno obliko max(z, 0) − z · y + ln(1 + e^{−|z|}). Napaka je povprečje po vseh pikslih in slikah paketa.')
    D.table(['Način', 'Izhod', 'Aktivacija', 'Izguba'],
            [['1', '2 kanala', 'softmax', 'Cross-Entropy'], ['2', '1 kanal', 'sigmoida', 'Binary Cross-Entropy'], ['**3 (uporabljen)**', '1 kanal', 'v izgubi', 'BCE with Logits']],
            'Trije načini zadnjega sloja iz navodil.', widths=[4, 3, 4, 5])
    D.h('2.6 Optimizator Adam', 2)
    D.eq('m = β_{1}m + (1 − β_{1})g,   v = β_{2}v + (1 − β_{2})g^{2},   w ← w − η · m̂ / (√v̂ + ε)')
    D.p('g je gradient, η hitrost učenja (0,0001). Adam prilagodi korak vsaki uteži posebej.')
    D.h('2.7 Metriki IoU in Dice', 2)
    D.eq('IoU = TP / (TP + FP + FN)          Dice = 2TP / (2TP + FP + FN) = 2 · IoU / (1 + IoU)')
    D.p('TP so pravilno najdeni piksli besedila, FP napačno označeni, FN spregledani. Pravilno napovedanega ozadja (TN) metriki ne upoštevata.')
    fig(D, 'dodatna_iou.png', 'Primer izračuna.', width=15)

    D.h('3 Priprava podatkov', 1)
    D.p('DIV2K ima 800 učnih in 100 validacijskih fotografij visoke ločljivosti. Zadnjih 100 učnih fotografij je odloženih za test.')
    fig(D, 'nb_03_0.jpg', 'Primeri fotografij.', 'poglavje 1')
    D.h('3.1 Postopek', 2)
    fig(D, 'nb_05_0.jpg', 'Od ozadja do vhoda in ciljne maske.', 'poglavje 2.1')
    D.bullets(['**Besedilo:** 1 do 6 vrstic iz a–z, A–Z, 0–9 in presledkov.', f'**Pisave:** {R["pisav"]} pisav (8 Hershey iz OpenCV, ostale TrueType), naključna debelina.',
               '**Velikost:** velike črke so visoke približno 14–110 pikslov, porazdelitev je logaritemska.', '**Sestavljanje:** I = (1 − M) · B + M · F, B in F sta iz različnih fotografij.',
               '**Zavrnitev:** če v izrezu ostane manj kot 150 pikslov besedila, se vzorec ustvari znova.'])
    fig(D, 'nb_07_0.jpg', 'Vpliv linearne interpolacije na rob.', 'poglavje 2.2', 13)
    D.h('3.2 Augmentacija', 2)
    D.p('Rotacija, skaliranje in preslikavi so združeni v eno afino matriko, zato se slika interpolira samo enkrat. Pogoj, da v izrez ne pridejo robni piksli:')
    D.eq('128 · √2 / s ≤ 256   →   s ≥ 0,707   (uporabljeno 0,72–1,4)')
    fig(D, 'nb_09_0.jpg', 'Napačna in pravilna izvedba augmentacije.', 'poglavje 2.3')
    D.h('3.3 Učinki kamere', 2)
    D.p('Po geometrijski augmentaciji se na celi sliki naključno spremenijo svetlost in kontrast (verjetnost 50 %), doda se Gaussova neostrina (60 %, σ 0,3–1,8), '
        'šum (40 %, σ 1–10) in stiskanje JPEG (50 %, kakovost 40–95). Maska ostane enaka. V polovici slik je tekstura črk povečan majhen izsek druge '
        'fotografije (4–32 pikslov), zato so črke skoraj enobarvne. Navodila tega ne zahtevajo; razlog je opisan v poglavju 6.3.')
    fig(D, 'nb_11_0.jpg', 'Ista slika brez učinkov in z učinki.', 'poglavje 2.4')
    fig(D, 'nb_15_0.jpg', 'Primeri učnih parov.', 'poglavje 2.6')

    D.h('4 Implementacija mreže', 1)
    fig(D, 'arhitektura_nasa.png', 'Modificirana arhitektura iz navodil.')
    D.table(['Del', 'Kanali', 'Izhod', 'Parametri'],
            [['Down 1', '3 → 32', '32 × 128 × 128', '10.208'], ['Down 2', '32 → 64', '64 × 64 × 64', '55.552'], ['Down 3', '64 → 128', '128 × 32 × 32', '221.696'],
             ['dno', '128 → 256', '256 × 32 × 32', '885.760'], ['Up 3', '256 → 128', '128 × 64 × 64', '574.080'], ['Up 2', '128 → 64', '64 × 128 × 128', '143.680'],
             ['Up 1', '64 → 32', '32 × 256 × 256', '36.000'], ['Conv 1 × 1', '32 → 1', '1 × 256 × 256', '33'], ['skupaj', '', '', '1.927.009']],
            'Število parametrov po delih.', widths=[4, 4, 4.5, 3.5], bold_last=True)
    D.p('Osnovni gradnik in bloka:')
    for name in ('DownBlock', 'UpBlock', 'UNet.forward'):
        D.code(M.code_of('neural_network.py', name))
    D.p('Vsa koda je po korakih razložena v dokumentu Zagovor_koda.docx.')

    D.h('5 Učenje', 1)
    D.table(['Parameter', 'Vrednost'],
            [['optimizator', 'Adam'], ['hitrost učenja', '0,0001, stalna'], ['izguba', 'Binary Cross-Entropy with Logits'], ['epohe', '1000'], ['batch', '32'],
             ['učne slike na epoho', '1024 novih'], ['validacijske slike', '256 stalnih'], ['velikost', '256 × 256'], ['računanje', 'mešana natančnost na grafični kartici']],
            'Parametri učenja.', widths=[6, 10])
    fig(D, 'nb_26_0.jpg', 'Potek učenja.', 'poglavje 4.2')
    D.p('**Razlaga:** ' + veliko(UCENJE_POGLEJ), M.LEFT)
    D.table(['epoha', 'učna napaka', 'val. napaka', 'val. natančnost', 'val. IoU'], TABELA_EPOHE, 'Vrednosti med učenjem.', widths=[3, 3.3, 3.3, 3.4, 3])
    D.bullets(UCENJE_OPIS)

    D.h('6 Rezultati', 1)
    D.h('6.1 Test na 1000 umetnih slikah', 2)
    D.table(['Model', 'IoU', 'Dice'], TABELA_TEST, 'Povprečje ± standardni odklon na 1000 slikah.', widths=[6, 5, 5])
    D.bullets(TEST_OPIS)
    fig(D, 'nb_31_0.jpg', 'Porazdelitev metrik.', 'poglavje 5.2')
    D.table(['kontrast med črkami in okolico', 'povprečni IoU'], TABELA_KONTRAST, 'IoU glede na kontrast (vsaka skupina je četrtina slik).', widths=[8, 6])
    fig(D, 'nb_33_0.jpg', 'Prvih šest testnih slik. ' + veliko(TEST_POGLEJ[1]), 'poglavje 5.3')
    fig(D, 'nb_35_0.jpg', 'Štiri najslabše slike. ' + veliko(TEST_POGLEJ[2]), 'poglavje 5.3', 15)
    D.h('6.2 Fotografije', 2)
    for f in FOTO:
        fig(D, f['slika'], f['naslov'], f'poglavje 6, „{f["kje"]}“')
        D.p(f['razlaga'], M.LEFT)

    D.h('6.3 Vpliv učinkov kamere', 2)
    D.table(['Model', 'IoU, test brez učinkov', 'IoU, test z učinki'], TABELA_PRIMERJAVA, 'Dve učenji z enakimi nastavitvami, 1000 slik.', widths=[6, 5, 5])
    fig(D, 'nb_45_0.jpg', 'Isti fotografiji in izrez trgovine pri obeh modelih.', 'poglavje 6, „Vpliv učinkov kamere“', 15)
    D.bullets(PRIMERJAVA_OPIS)

    D.h('7 Omejitve in izboljšave', 1)
    D.bullets(OMEJITVE)

    D.h('8 Možna vprašanja z odgovori', 1)
    D.p(f'Spodaj je {len(QA)} vprašanj. Odgovore povej s svojimi besedami.')
    M.qa(D, QA)

    D.h('9 Slovarček', 1)
    D.table(['Slovensko', 'Angleško'], [list(x) for x in [
        ('semantična segmentacija', 'semantic segmentation'), ('maska', 'mask, ground truth'), ('preskočna povezava', 'skip connection'),
        ('pot navzdol / navzgor', 'encoder / decoder'), ('dno mreže', 'bottleneck'), ('transponirana konvolucija', 'transposed convolution'),
        ('združevanje največjih vrednosti', 'max pooling'), ('receptivno polje', 'receptive field'), ('paketna normalizacija', 'batch normalization'),
        ('logit', 'logit'), ('binarna križna entropija', 'binary cross-entropy'), ('hitrost učenja', 'learning rate'), ('paket', 'batch'),
        ('prekomerno prileganje', 'overfitting'), ('presek, deljen z unijo', 'intersection over union, Jaccard index'), ('Dice koeficient', 'Dice–Sørensen coefficient, F1'),
        ('mehčanje robov', 'anti-aliasing'), ('uhajanje podatkov', 'data leakage'), ('domenski razkorak', 'domain gap'), ('mešana natančnost', 'mixed precision')]],
        'Slovarček pojmov.', widths=[8, 8])
    M.finish(D, M.HERE / 'Zagovor_Semanticna_segmentacija.docx')


if __name__ == '__main__':
    build()
