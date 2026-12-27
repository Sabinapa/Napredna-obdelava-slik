"""Zagovor_preprosto.docx: gradivo za zagovor brez predznanja.   Zagon: python zagovor/make_docx_preprosto.py"""
import docx_orodja as M
import dodatne_slike
from rezultati import FOTO, PRIMERJAVA_POGLEJ, R, TEST_POGLEJ, UCENJE_POGLEJ, ZAKLJUCNI_STAVEK

IMG = M.IMG

NAVODILA = {
    'podatki': [
        ('Uporaba zbirke DIV2K (učna in validacijska)', '700 učnih, 100 validacijskih, 100 testnih fotografij', 'pogl. 1, izpis'),
        ('Naključna fotografija za ozadje', 'naključen izrez naključne fotografije', 'pogl. 2.1, slika „ozadje B“'),
        ('Naključna, drugačna fotografija za teksturo besedila', 'vedno druga fotografija kot za ozadje', 'pogl. 2.1, „tekstura F“'),
        ('Male in velike črke, števke, presledki', 'naključno besedilo iz teh znakov', 'pogl. 2.6, primeri'),
        ('Naključna pisava, velikost in debelina', f'{R["pisav"]} pisav, višina črk približno 14–110 pikslov', 'pogl. 2.5, tabela'),
        ('Linearna interpolacija I = (1 − M)·B + M·F', 'mehki robovi črk', 'pogl. 2.2, povečava'),
        ('Augmentacija, 512 × 512 in izrez 256 × 256', 'rotacija, skaliranje, obe preslikavi', 'pogl. 2.3'),
        ('(dodano) Učinki kamere', 'svetlost, neostrina, šum, JPEG', 'pogl. 2.4'),
        ('Vhod med 0 in 1, pravi vrstni red dimenzij', 'oblika (3, 256, 256), vrednosti 0–1', 'pogl. 2.5, izpis'),
        ('Zapis širine, višine, števila učnih in testnih slik', '256, 256, 1024 na epoho, 1000', 'pogl. 2.5, tabela'),
        ('Izris nekaj umetnih slik', '16 slik z maskami', 'pogl. 2.6'),
    ],
    'mreza': [
        ('Down 32 → 64 → 128, dno 2 × 256, Up 128 → 64 → 32, Conv 1 × 1', 'natanko tako', 'pogl. 3, izpis torchinfo'),
        ('Down: 2 × (Conv, BatchNorm, ReLU), MaxPool 2 × 2', 'razred DownBlock', 'pogl. 3, koda'),
        ('Up: ConvTranspose2d 2 × 2, 2 × (Conv, BatchNorm, ReLU)', 'razred UpBlock', 'pogl. 3, koda'),
        ('Preskočne povezave pred MaxPool, konkatenacija', 'skip in torch.cat', 'pogl. 3, koda'),
        ('Konvolucija ne spremeni velikosti', 'padding = 1', 'pogl. 3, koda in izpis'),
        ('Prikaz strukture mreže', 'torchinfo.summary', 'pogl. 3'),
    ],
    'ucenje': [
        ('Paketno učenje, batch 32', 'da', 'pogl. 4.1, tabela'),
        ('Adam, hitrost učenja 0,0001, BCE with Logits', 'da', 'pogl. 4.1, tabela'),
        ('Najmanj 1000 epoh po 1024 slik', '1000 epoh po 1024 novih slik', 'pogl. 4.1, tabela'),
        ('Validacija med učenjem, najmanj 256 slik', '256 slik po vsaki epohi', 'pogl. 4.1 in koda nn_train'),
        ('Spremljanje napake in natančnosti, graf na koncu', 'trije grafi in tabela', 'pogl. 4.2'),
    ],
    'test': [
        ('Test na 1000 umetnih slikah', '1000 slik iz fotografij, ki jih mreža ni videla', 'pogl. 5.2'),
        ('IoU in Dice, povprečje in standardni odklon', 'tabela za 5 modelov', 'pogl. 5.2, tabela'),
    ],
    'foto': [('Prikaz na treh izbranih fotografijah z besedilom', 'knjigi, škatla, trgovina (in dodatna grafika)', 'pogl. 6')],
    'oddaja': [
        ('Jupyter zvezek (.ipynb), zaledne funkcije lahko v .py', 'porocilo.ipynb in 4 datoteke .py', 'naloga.zip'),
        ('naloga.zip: porocilo.ipynb, .html in lastne .py, nič drugega', '6 datotek', 'oddaja/naloga.zip'),
        ('Grafi, slike, odgovori in komentirana koda v celicah', 'da', 'celo poročilo'),
    ],
}

KAJCE = {
    'podatki': [
        ('Kaj pa če bi bile testne fotografije iste kot učne?', 'Ocena bi bila prelepa, ker bi mreža ozadja že poznala. Zato je 100 fotografij odloženih samo za test.'),
        ('Kaj pa če bi piksle črk samo prekopirala, brez interpolacije?', 'Robovi bi bili nazobčani. Na pravih fotografijah so mehki, zato bi mreža tam delovala slabše.'),
        ('Kaj pa če bi vrtela kar sliko 256 × 256?', 'V kotih bi nastali črni trikotniki. Izgubili bi del slike, mreža pa bi se učila na črnih robovih, ki jih v resnici ni.'),
        ('Kaj pa če so črke in ozadje enake barve?', 'Tudi človek jih ne vidi. Take slike so v množici in znižajo povprečni rezultat.'),
    ],
    'mreza': [
        ('Kaj pa če odstranim preskočne povezave?', 'Mreža bi še vedno približno našla besedilo, robovi črk pa bi bili zabrisani, ker se natančen položaj pri zmanjševanju izgubi.'),
        ('Kaj pa če odstranim MaxPool?', 'Mreža bi videla samo majhno okolico vsakega piksla in porabila veliko več pomnilnika. Velike črke bi težko prepoznala.'),
        ('Kaj pa če bi imela dva izhodna kanala?', 'To je 1. način iz navodil: softmax in Cross-Entropy. Pri dveh razredih da praktično isto, uporaben pa je pri več razredih.'),
        ('Kaj pa če dam mreži večjo sliko?', 'Deluje, ker ima samo konvolucije. Stranici morata biti deljivi z 8, zato rob po potrebi dopolnimo.'),
    ],
    'ucenje': [
        ('Kaj pa če bi se učila vedno na istih 1024 slikah?', 'Lahko bi si jih zapomnila na pamet (prekomerno prileganje). Zato vsako epoho dobi nove.'),
        ('Kaj pa če bi bila hitrost učenja veliko večja?', 'Popravki bi bili preveliki in napaka bi skakala. Če bi bila veliko manjša, bi učenje trajalo zelo dolgo.'),
        ('Zakaj validacijska napaka malo skače?', 'Validacija je narejena na samo 256 slikah, uteži pa se po vsaki epohi malo spremenijo. Pomemben je trend.'),
    ],
    'test': [
        ('Zakaj ne poročate samo natančnosti?', f'Besedilo zavzame le majhen del slike. Mreža, ki bi povsod rekla „ozadje“, bi imela približno {R["ozadje"]} natančnost, a IoU 0.'),
        ('Zakaj je Dice vedno večji od IoU?', 'Ker je Dice = 2·IoU / (1 + IoU). Merita isto stvar na drugi lestvici. Enaka sta samo pri 0 in 1.'),
        ('Kaj pa če spremenim prag 0,5?', 'Nižji prag označi več pikslov (manj spregledanih, več napačnih), višji prag manj.'),
    ],
    'foto': [
        ('Zakaj na fotografijah ni IoU?', 'Ker nimamo prave maske. Morali bi jo ročno narisati, zato rezultat ocenimo na pogled.'),
        ('Kaj pa ročno napisano besedilo?', 'Verjetno bi delovalo slabše, ker se je mreža učila na računalniških pisavah.'),
    ],
}

PRIMER = {
    'podatki': ('imena `load_dataset` in `data_generator`, prikaz slik in mask v dveh vrsticah, število slik (1024, 256, 1000).',
                'kode generatorja v primeru ni. Testne fotografije so ločene od učnih (primer opozarja „TRAIN-TEST SPLIT!!“), dodani so prikaz postopka, povečava robov, augmentacije in učinki kamere.'),
    'mreza': ('imena razredov in število parametrov iz izpisa torchinfo.', 'razredi so napisani po shemi iz navodil.'),
    'ucenje': ('klic `nn_train`, slovar history, Adam in BCEWithLogitsLoss.',
               'hitrost učenja 0,0001 (primer 0,00001), prikazanih je vseh 1000 epoh (primer 10), poleg napake sta še natančnost in IoU.'),
    'test': ('primerjava modelov po različnem številu epoh ter izpis povprečja in standardnega odklona za IoU in Dice.',
             'primer primerja 300, 880 in 1000 epoh, tu so 100, 300, 500 in 1000. Dodani so histogram, najslabši primeri in vpliv kontrasta.'),
    'foto': ('prikaz vhoda in izhoda na fotografiji.', 'tri fotografije namesto ene, dodana sta verjetnost in rdeča oznaka na fotografiji.'),
}


def extras(D, key, koda):
    D.p(f'**Koda za ta korak:** Zagovor_koda.docx, poglavje {koda}.', M.LEFT)
    if key in PRIMER:
        a, b = PRIMER[key]
        D.note(f'**Iz profesorjevega primera:** {a} **Drugače:** {b}')
    D.table(['Kaj zahtevajo navodila', 'Kako je narejeno', 'Kje v poročilu'], [[z if z.startswith('(dodano)') else '✓ ' + z, i, k] for z, i, k in NAVODILA[key]],
            'Kontrolni seznam navodil za ta korak.', widths=[6.5, 5, 4.5], size=10)
    if key in KAJCE:
        D.h('Kaj pa če …?', 2)
        for q, a in KAJCE[key]:
            D.note(f'**{q}** {a}')


def fig(D, name, caption, where, look, width=16):
    D.fig(IMG / name, f'{caption} [{"v poročilu: " + where if where else "ni v poročilu, dodatna razlaga"}]', width)
    D.p(f'**Na sliki poglej:** {look}', M.LEFT)


def build():
    M.extract_notebook_images(); dodatne_slike.vse()
    D = M.new_doc()
    M.title_page(D, 'Preprosta razlaga za zagovor', 'brez predznanja, s primeri iz življenja')
    M.toc(D, '1-1')

    # ------------------------------------------------------------------ uvod
    D.h('Kako uporabljati to gradivo', 1)
    D.p('Poglavja sledijo poročilu. Pri vsakem koraku so ideja s primerom iz življenja, slike z oznako, **kje v poročilu** so, '
        'kontrolni seznam navodil, vprašanja „Kaj pa če …?“ in okvirček **Kaj povem na zagovoru**. Na koncu sta vodič po '
        'poročilu in plonk listek na eni strani.')
    D.table(['Dokument', 'Za kaj je'],
            [['Zagovor_preprosto.docx', 'ta dokument: razumevanje vaje'],
             ['Zagovor_koda.docx', 'razlaga kode in recepti za prikaz v živo'],
             ['Zagovor_Semanticna_segmentacija.docx', 'podrobna teorija, rezultati in več vprašanj']], 'Kateri dokument uporabiti.', widths=[8, 8])
    D.h('Celotna vaja v 30 sekundah', 2)
    D.note('**Naredili smo program, ki na sliki najde besedilo.** Za vsak piksel pove: besedilo ali ozadje. Učne slike smo naredili '
           'sami: na fotografijo smo izpisali naključne črke, zato vedno vemo, kje je besedilo. Na njih smo 1000 epoh učili mrežo '
           f'U-Net. Na 1000 novih slikah doseže IoU {R["iou"]} in Dice {R["dice"]}. Preizkusili smo jo tudi na treh pravih fotografijah.')

    # ------------------------------------------------------------------ 1
    D.h('1 Kaj je semantična segmentacija', 1)
    D.p('**Segmentacija** pomeni razdeliti sliko na dele. **Semantična** pomeni, da ima vsak del pomen. Pri nas sta pomena dva: '
        '**besedilo** (1, belo) in **ozadje** (0, črno). Sliki iz samih ničel in enic pravimo **maska**.')
    D.p('**Primer iz življenja:** pobarvanka. S flomastrom pobarvaš vsako črko na fotografiji, vsega drugega se ne dotakneš. '
        'Mreža se nauči barvati sama.')
    D.table(['Naloga', 'Vprašanje', 'Odgovor'],
            [['klasifikacija', 'Ali je na sliki besedilo?', 'da / ne za celo sliko'],
             ['detekcija', 'Kje približno je?', 'pravokotnik okoli besedila'],
             ['**semantična segmentacija**', 'Kateri piksli so besedilo?', 'odgovor za vsak piksel']],
            'Razlika med tremi podobnimi nalogami.', widths=[5, 5.5, 5.5])
    D.p('Mreža **ne bere**. Ne ve, da piše „UMORKE“, ampak samo, kateri piksli so del črk.')
    D.p('**Mali račun:** slika 256 × 256 ima 65.536 pikslov. Mreža torej pri eni sliki odgovori 65.536-krat.')
    D.note('**Kaj povem na zagovoru:** „Semantična segmentacija vsakemu pikslu določi razred. Pri tej vaji sta razreda dva, besedilo in '
           'ozadje, zato je izhod črno-bela maska enake velikosti kot slika.“')

    # ------------------------------------------------------------------ 2
    D.h('2 Korak 1: priprava slik', 1)
    D.h('Zakaj umetne slike', 2)
    D.p('Mreža se uči iz primerov z rešitvami. Na pravih fotografijah bi morali vsako črko ročno pobarvati. Če pa besedilo '
        'napišemo **sami**, rešitev že imamo, in to brezplačno za poljubno število slik.')
    D.p('**Primer iz življenja:** učiteljica, ki sama sestavi naloge, že pozna vse rešitve.')
    fig(D, 'nb_03_0.jpg', 'Fotografije iz zbirke DIV2K.', 'poglavje 1', 'fotografije so zelo različne. Zato mreža vidi veliko vrst ozadij.')
    D.h('Pet korakov', 2)
    D.numbered(['Iz naključne fotografije izrežemo **ozadje (B)**.', 'Na črno sliko z belo napišemo naključno besedilo. To je **maska (M)**.',
                'Iz **druge** fotografije vzamemo **teksturo (F)**, s katero zapolnimo črke.', 'Vse skupaj zavrtimo, povečamo ali pomanjšamo in obrežemo na 256 × 256.', 'Dodamo **učinke kamere**: svetlost, neostrino, šum in JPEG.'])
    fig(D, 'nb_05_0.jpg', 'Kako nastane ena učna slika.', 'poglavje 2.1',
        'prikazani so prvi štirje koraki. Predzadnja slika je zavrten in obrezan vhod, zadnja je pravilni odgovor. Besedilo je na obeh na istem mestu in enako zasukano.')
    D.h('Mešanje dveh fotografij', 2)
    D.eq('I = (1 − M) · B + M · F')
    D.p('**Primer iz življenja:** šablona in barva. Kjer je v šabloni luknja (M = 1), pride barva iz F. Kjer je ni (M = 0), ostane ozadje B.')
    D.table(['M', 'račun (B = 0,2, F = 0,8)', 'rezultat', 'kje'],
            [['0', '1 · 0,2 + 0 · 0,8', '0,2', 'ozadje'], ['1', '0 · 0,2 + 1 · 0,8', '0,8', 'sredina črke'],
             ['0,5', '0,5 · 0,2 + 0,5 · 0,8', '0,5', 'rob črke: vmesna barva']], 'Mali račun za en piksel.', widths=[2, 6, 3, 5])
    fig(D, 'nb_07_0.jpg', 'Oster in mehek rob črke.', 'poglavje 2.2', 'na srednji sliki je rob nazobčan kot stopnice, na desni ima vmesne barve.', 14)
    D.h('Augmentacija', 2)
    D.p('**Augmentacija** pomeni, da slike malo spreminjamo, da jih je več vrst. **Primer iz življenja:** vožnjo vadiš podnevi, ponoči in v dežju, '
        'ne samo na enem parkirišču.')
    D.p('Delamo na večji sliki 512 × 512 in na koncu vzamemo samo sredino. Tako črni koti, ki nastanejo pri vrtenju, ostanejo zunaj.')
    fig(D, 'nb_09_0.jpg', 'Augmentacija.', 'poglavje 2.3', 'prva slika ima črne kote (napačen način). Na drugih štirih jih ni.')
    D.h('Učinki kamere: naša najpomembnejša dopolnitev', 2)
    D.p('Prva naučena mreža je bila na umetnih slikah odlična, na pravih fotografijah pa skoraj slepa. Umetno prilepljene črke so bile vedno '
        '**podobno ostre**, zato se je mreža naučila iskati ostrino in ne oblike črk.')
    D.p('**Primer iz življenja:** otrok prepoznava pse samo po rdeči ovratnici, ker so jo imeli vsi psi v knjigi. Na ulici psa brez ovratnice ne prepozna. '
        'Rešitev je knjiga s psi z različnimi ovratnicami in brez njih.')
    D.p('Zato vsako sliko naključno posvetlimo ali potemnimo, malo zameglimo, dodamo šum ali jo stisnemo kot JPEG. Črke so tudi pogosteje skoraj enobarvne.')
    fig(D, 'nb_11_0.jpg', 'Ista slika brez učinkov in z naključnimi učinki kamere.', 'poglavje 2.4', 'spremeni se cela slika, črke pa ostanejo na istem mestu. Maska je zato enaka.')
    fig(D, 'nb_15_0.jpg', 'Učne slike (zgoraj) in njihove maske (spodaj).', 'poglavje 2.6',
        'velikosti, pisave, koti in barve so različni. Ena maska je lahko povsem črna: 5 % učnih slik namenoma nima besedila.')
    D.h('Tri skupine slik', 2)
    D.table(['Skupina', 'Primer iz življenja', 'Koliko'],
            [['učna', 'naloge za vajo', '1024 na epoho, vsakič nove'], ['validacijska', 'poskusni test med učenjem', '256, vedno iste'],
             ['testna', 'pravi izpit na koncu', '1000']], 'Učna, validacijska in testna množica.', widths=[4, 7, 5])
    extras(D, 'podatki', '1 in 2')
    D.note('**Kaj povem na zagovoru:** „Učne slike generiram sama iz fotografij DIV2K, ker tako poznam pravilno masko. Za ozadje in teksturo '
           'vzamem različni fotografiji in ju zmešam z linearno interpolacijo, da so robovi mehki. Augmentacijo delam na 512 × 512 in obrežem na '
           '256 × 256, da ni črnih robov. Dodam še učinke kamere, ker brez njih mreža na pravih fotografijah odpove. Testne fotografije so ločene od učnih.“')

    # ------------------------------------------------------------------ 3
    D.h('3 Korak 2: mreža U-Net', 1)
    D.h('Kaj je nevronska mreža', 2)
    D.p('To je velik račun z veliko nastavljivimi števili (**utežmi**), pri nas jih je **1.927.009**. Na začetku so naključna. Med učenjem '
        'jih po malem popravljamo, dokler odgovori niso dobri.')
    D.p('**Konvolucija** je majhno okence 3 × 3, ki drsi čez sliko in išče vzorec, na primer navpično črto. Vsak filter išče svoj vzorec.')
    D.h('Zakaj oblika črke U', 2)
    fig(D, 'arhitektura_nasa.png', 'Zgradba mreže iz navodil.', None,
        'levo gremo **navzdol** (slika je vedno manjša), desno **navzgor** (spet večja). Črtkane puščice so preskočne povezave. '
        'V poročilu je ista zgradba v poglavju 3 kot izpis torchinfo.')
    D.p('**Primer iz življenja:** iskanje mesta na zemljevidu. Najprej **oddaljiš** pogled in ugotoviš, *kaj* je na sliki. Potem **približaš** in '
        'poiščeš, *kje točno*. Preskočna povezava je fotografija, ki si jo narediš pred oddaljevanjem, da podrobnosti ne pozabiš.'.replace('*kaj*', '„kaj“').replace('*kje točno*', '„kje točno“'))
    fig(D, 'dodatna_maxpool.png', 'MaxPool: iz vsakega kvadrata 2 × 2 ostane največje število.', None,
        'slika postane pol manjša, najmočnejši odzivi pa ostanejo.', 10)
    D.table(['Del', 'Kaj naredi', 'Velikost'],
            [['vhod', 'barvna slika', '3 × 256 × 256'], ['Down 1, 2, 3', 'išče vzorce, sliko razpolovi', '32, 64, 128 kanalov; 256 → 128 → 64 → 32'],
             ['dno', 'vidi največ okolice', '256 × 32 × 32'], ['Up 3, 2, 1', 'poveča, doda shranjene podrobnosti', '128, 64, 32 kanalov; 32 → 64 → 128 → 256'],
             ['Conv 1 × 1', 'eno število na piksel', '1 × 256 × 256']], 'Pot slike skozi mrežo.', widths=[3.5, 6, 6.5], size=10)
    D.h('Gradniki v enem stavku', 2)
    D.bullets(['**ReLU:** negativna števila postavi na 0. Brez tega bi bila cela mreža samo en preprost račun.',
               '**BatchNorm:** števila uravna na podobno velikost, da je učenje hitrejše in stabilnejše.',
               '**Padding 1:** doda rob, da slika ostane enako velika.',
               '**ConvTranspose2d:** iz enega piksla naredi štiri, kako, pa se nauči.',
               '**Konkatenacija:** dva kupa kanalov zloži enega na drugega (32 + 32 = 64).'])
    D.h('Primerjava z izvornim U-Net', 2)
    fig(D, 'arhitektura_izvorna.png', 'Izvorna arhitektura iz navodil.', None,
        'gre globlje (do 1024 filtrov) in ima na koncu 2 kanala. Naša ima tri nivoje, največ 256 filtrov in 1 kanal, zato se uči hitreje.', 9)
    extras(D, 'mreza', '3')
    D.note('**Kaj povem na zagovoru:** „U-Net ima pot navzdol, kjer mreža razume širšo okolico, in pot navzgor, kjer dobi natančen položaj. '
           'Preskočne povezave prenesejo podrobnosti, ki bi se pri MaxPool izgubile. Zadnja konvolucija 1 × 1 da eno število za vsak piksel.“')

    # ------------------------------------------------------------------ 4
    D.h('4 Korak 3: učenje', 1)
    D.h('En korak učenja', 2)
    D.numbered(['Mreži pokažemo paket **32 slik**.', 'Za vsak piksel napove verjetnost besedila.', 'Napoved primerjamo s pravo masko in izračunamo **napako (loss)**.',
                'Vsako utež malo popravimo v smer, ki napako zmanjša.'])
    D.p('**Primer iz življenja:** met na koš. Vržeš, vidiš, da si zgrešil v levo, in naslednjič popraviš.')
    D.p('**Epoha** je 1024 slik, torej 1024 / 32 = **32 korakov**. V 1000 epohah je to 32.000 korakov in več kot milijon različnih slik. '
        f'Na grafični kartici je trajalo {R["cas"]}.')
    D.h('Logit, sigmoida in napaka', 2)
    D.p('Mreža vrne **logit**: poljubno število. **Sigmoida** ga pretvori v verjetnost med 0 in 1. Logit 0 pomeni 50 %, logit 2 približno 88 %, logit −2 približno 12 %.')
    fig(D, 'dodatna_sigmoida.png', 'Levo sigmoida, desno kazen za napačen odgovor.', None, 'desno: bolj ko je mreža prepričana v napačen odgovor (levi del), večja je kazen.', 14)
    D.table(['Piksel je besedilo, mreža pravi', 'kazen −ln(p)', 'pomen'],
            [['90 %', '0,11', 'dobro, majhna kazen'], ['50 %', '0,69', 'ugiba'], ['10 %', '2,30', 'prepričana in narobe, velika kazen']],
            'Mali račun za Binary Cross-Entropy.', widths=[7, 4, 5])
    D.p('Uporabljamo **BCEWithLogitsLoss**, ki sigmoido in kazen izračuna skupaj. Tako pri zelo velikih številih ne pride do težav z zaokroževanjem.')
    D.h('Potek učenja', 2)
    fig(D, 'nb_26_0.jpg', 'Napaka, natančnost in IoU med učenjem.', 'poglavje 4.2', UCENJE_POGLEJ)
    extras(D, 'ucenje', '4')
    D.note('**Kaj povem na zagovoru:** „Mrežo sem učila 1000 epoh z optimizatorjem Adam, hitrostjo učenja 0,0001 in paketi po 32 slik. Po vsaki '
           'epohi sem na 256 validacijskih slikah izmerila napako in natančnost. Učna in validacijska napaka sta si blizu, zato ni znakov močnega prekomernega prileganja.“')

    # ------------------------------------------------------------------ 5
    D.h('5 Korak 4: test z IoU in Dice', 1)
    D.p('Maski primerjamo tako, da pogledamo, koliko se **prekrivata**.')
    D.bullets(['**Presek:** piksli, ki so besedilo v obeh maskah.', '**Unija:** piksli, ki so besedilo v vsaj eni.'])
    D.p('**Primer iz življenja:** dva človeka na zemljevidu obkrožita isti gozd. Bolj ko se kroga prekrivata, bolj se strinjata.')
    fig(D, 'dodatna_iou.png', 'Mali račun za IoU in Dice.', None, 'maski sta enako veliki, a zamaknjeni za eno vrstico. IoU je že samo 0,50. Metriki sta torej strogi.', 15)
    D.table(['Metrika', 'Rezultat na 1000 slikah'], [['IoU', R['iou_std']], ['Dice', R['dice_std']]], 'Rezultat končnega modela (povprečje ± standardni odklon).', widths=[5, 9])
    D.p('**Standardni odklon** pove, koliko se slike med seboj razlikujejo. Večji odklon pomeni, da je na nekaterih slikah rezultat odličen, na nekaterih pa slab.')
    fig(D, 'nb_31_0.jpg', 'Porazdelitev IoU in Dice.', 'poglavje 5.2', TEST_POGLEJ[0])
    fig(D, 'nb_33_0.jpg', 'Prvih šest testnih slik in modeli po različnem številu epoh.', 'poglavje 5.3', TEST_POGLEJ[1])
    fig(D, 'nb_35_0.jpg', 'Štiri najslabše slike.', 'poglavje 5.3', TEST_POGLEJ[2], 12)
    extras(D, 'test', '5')
    D.note(f'**Kaj povem na zagovoru:** „Na 1000 slikah iz fotografij, ki jih mreža ni videla, je IoU {R["iou_std"]} in Dice {R["dice_std"]}. '
           'Slabše so predvsem slike z nizkim kontrastom med črkami in ozadjem.“')

    # ------------------------------------------------------------------ 6
    D.h('6 Korak 5: prave fotografije', 1)
    D.p('Mreža je vadila samo na umetnih slikah. **Primer iz življenja:** vožnja na poligonu in nato na cesti. Zato preverimo še prave fotografije.')
    for f in FOTO:
        fig(D, f['slika'], f['naslov'], f'poglavje 6, „{f["kje"]}“', f['poglej'])
    fig(D, 'nb_45_0.jpg', 'Učenje brez učinkov kamere in z njimi.', 'poglavje 6, „Vpliv učinkov kamere“', PRIMERJAVA_POGLEJ, 15)
    extras(D, 'foto', '6')
    D.note('**Kaj povem na zagovoru:** „' + R['foto_povzetek'] + '“')

    # ------------------------------------------------------------------ 7
    D.h('7 Vodič po poročilu', 1)
    D.table(['Poglavje', 'Kaj pokažeš', 'Kaj poveš'],
            [['1 Zbirka DIV2K', 'izpis in fotografije', '700 / 100 / 100, brez prekrivanja'],
             ['2 Generiranje', 'postopek, robovi, augmentacija, učinki kamere', 'I = (1 − M)·B + M·F, 512 → 256'],
             ['3 Mreža', 'izpis torchinfo', 'oblika U, preskočne povezave, 1,93 milijona uteži'],
             ['4 Učenje', 'tabela in grafi', 'Adam, 0,0001, 1000 epoh, napaka pada'],
             ['5 Test', 'tabela in primeri', f'IoU {R["iou"]}, Dice {R["dice"]}'],
             ['6 Fotografije', 'knjigi, škatla, trgovina', 'kje deluje, kje se zmoti in zakaj'],
             ['7 Zaključek', 'zadnje točke', 'povzetek in izboljšave']], 'Kaj pokazati in povedati.', widths=[3.5, 5.5, 7], size=10)
    extras(D, 'oddaja', '7 (prikaz v živo)')

    D.h('8 Kratka vprašanja in odgovori', 1)
    M.qa(D, [
        ('Kaj je maska?', 'Slika iz ničel in enic: 1 = besedilo, 0 = ozadje.'),
        ('Zakaj umetne slike?', 'Ker masko dobimo samodejno in lahko naredimo poljubno število primerov.'),
        ('Zakaj je tekstura iz druge fotografije?', 'Da mreža ne išče samo enobarvnih črk, ampak se nauči oblike.'),
        ('Kaj naredi MaxPool?', 'Sliko razpolovi: iz vsakega kvadrata 2 × 2 vzame največjo vrednost.'),
        ('Čemu služijo preskočne povezave?', 'Vrnejo natančen položaj robov, ki se pri zmanjševanju izgubi.'),
        ('Zakaj konkatenacija in ne seštevanje?', 'Obe informaciji ostaneta ločeni, naslednja konvolucija pa se nauči, kako ju združiti.'),
        ('Zakaj na koncu ni sigmoide?', 'Ker jo vsebuje BCEWithLogitsLoss. Pri uporabi jo dodamo sami.'),
        ('Kaj je epoha?', 'En krog učenja: 1024 slik oziroma 32 paketov.'),
        ('Kaj je prekomerno prileganje?', 'Mreža se nauči učne primere na pamet in je na novih slabša.'),
        ('Zakaj učinki kamere?', 'Brez njih se mreža zanaša na umetno ostrino črk in na pravih fotografijah odpove.'),
        ('Kako je izbran končni model?', f'Po najnižji validacijski napaki (epoha {R["best"]}), brez gledanja testnih slik.'),
        ('Razlika med IoU in Dice?', 'IoU deli presek z unijo, Dice dvakratni presek z vsoto velikosti. Dice je višji.'),
        ('Kje se mreža zmoti?', 'Pri črkah, ki so podobne ozadju, pri zelo drobnih napisih in pri oblikah, podobnih črkam.'),
        ('Kako bi jo izboljšali?', 'Daljše učenje, več vrst besedila (obrobe, perspektiva, strešice), dodane prave označene fotografije, globlja mreža.')])

    # ------------------------------------------------------------------ 9
    D.h('9 Plonk listek', 1)
    D.table(['kaj', 'vrednost'],
            [['naloga', 'za vsak piksel: besedilo (1) ali ozadje (0)'], ['fotografije', 'DIV2K: 700 učnih, 100 validacijskih, 100 testnih'],
             ['slika', '256 × 256, RGB, vrednosti 0–1'], ['mešanje', 'I = (1 − M)·B + M·F'],
             ['augmentacija', 'rotacija, skala 0,72–1,4, preslikavi; 512 → 256'], ['učinki kamere', 'svetlost, neostrina, šum, JPEG'],
             ['mreža', 'U-Net: 32, 64, 128, dno 256, 128, 64, 32, Conv 1 × 1'], ['uteži', '1.927.009'],
             ['učenje', 'Adam, 0,0001, batch 32, 1000 epoh × 1024 slik'], ['napaka', 'BCEWithLogitsLoss'], ['čas učenja', R['cas']],
             ['končni model', f'epoha {R["best"]}, najnižja validacijska napaka'], ['test', '1000 slik, prag 0,5'],
             ['IoU', R['iou_std']], ['Dice', R['dice_std']], ['fotografije', 'knjigi, škatla, trgovina']],
            'Vse pomembne številke.', widths=[4, 12], size=11)
    D.note('**Zaključni stavek:** „' + ZAKLJUCNI_STAVEK + '“')
    M.finish(D, M.HERE / 'Zagovor_preprosto.docx')


if __name__ == '__main__':
    build()
