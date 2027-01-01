"""Zagovor_preprosto.docx: gradivo za zagovor brez predznanja.   Zagon: python zagovor/make_docx_preprosto.py"""
import docx_orodja as M
import dodatne_slike
from rezultati import DESET_POGLEJ, FOTO, IZSEK_POGLEJ, NAJSLABSI_POGLEJ, PORAZDELITEV_POGLEJ, R, TABELA_TEST, UCENJE_POGLEJ, ZAKLJUCNI_STAVEK

IMG = M.IMG

# (zahteva iz navodil, kako je narejeno, kje v poročilu)
NAVODILA = {
    'podatki': [
        ('Podatkovna zbirka DIV2K (učna in validacijska)', '700 učnih, 100 validacijskih, 100 testnih fotografij', 'pogl. 1, izpis'),
        ('Naključna fotografija, naključen izrez 256 × 256', 'funkcija random_crop', 'pogl. 2.1, koda'),
        ('Naključna maska z debelejšimi črtami', 'lomljena črta skozi 3–6 točk, debelina 6–12', 'pogl. 2.1, koda; 2.2'),
        ('Maska: 1 = znano, 0 = luknja, en kanal', 'vrednosti samo 0 in 1', 'pogl. 2.3, izpis'),
        ('Maskirana slika je v luknji črna', 'slika · maska', 'pogl. 2.4, druga vrstica'),
        ('Vrednosti med 0 in 1, pravi vrstni red dimenzij', 'oblika (3, 256, 256)', 'pogl. 2.3, izpis'),
        ('Zapis širine, višine, števila učnih in testnih slik', '256, 256, 1024 na epoho, 1000', 'pogl. 2.3, tabela'),
        ('Izris izvorne slike, maskirane slike in maske', '8 primerov', 'pogl. 2.4'),
    ],
    'mreza': [
        ('PartialConv2d: maska, konvolucija, štetje, nova maska, normalizacija', 'natanko po formuli', 'pogl. 3.1, koda in primer'),
        ('PartialBlock: PartialConv2d, BatchNorm2d, ReLU', 'razred PartialBlock', 'pogl. 3.1, koda'),
        ('Bloki 32, 64, 128, 128 (koraki 1, 2, 2, 2)', 'enkoder 1–4', 'pogl. 3.2, tabela'),
        ('UpSample, bloka 64 in 32, PartialConv2d 3', 'dekoder 3, dekoder 2, izhod', 'pogl. 3.2, tabela'),
        ('Dodatne povezave med enkoderjem in dekoderjem', 'tri povezave, torch.cat', 'pogl. 3.2, koda'),
        ('Padding ohrani velikost', 'padding 1', 'pogl. 3.2'),
        ('Dovoljena združena (merged) maska', 'maksimum obeh mask', 'pogl. 3.2, up_and_concat'),
        ('Prikaz strukture (torchinfo.summary)', '427.875 parametrov', 'pogl. 3.2, izpis'),
    ],
    'ucenje': [
        ('Adam, hitrost učenja 0,0001', 'enako', 'pogl. 4.1, tabela'), ('Metrika izgube L1, podana funkcija', 'enaka funkcija loss_fn', 'pogl. 4.1, koda'),
        ('Najmanj 1000 epoh', '1000', 'pogl. 4.1'), ('Batch 32, vsaj 1024 slik na epoho', '32 in 1024', 'pogl. 4.1'),
        ('Spremljanje napake in natančnosti', 'L1 in PSNR v luknjah, tudi na validacijskih slikah', 'pogl. 4.2'),
        ('Graf napake učenja', 'levi graf', 'pogl. 4.2'), ('Zapis vseh parametrov', 'tabela', 'pogl. 4.1'),
    ],
    'test': [
        ('Vizualni test na 10 umetnih slikah', '10 vrstic', 'pogl. 5.1'), ('Izvorna, maskirana, maska in izhod NM', 'prvi štirje stolpci, peti je dodan', 'pogl. 5.1'),
        ('Statistični test na 1000 umetnih slikah', '1000 slik iz ločenih fotografij', 'pogl. 5.3'),
        ('Lastno izbrane metrike', 'L1, PSNR, SSIM v luknjah', 'pogl. 5.2'), ('Povprečje in standardni odklon', 'za vsako metriko', 'pogl. 5.3, tabela'),
    ],
    'foto': [('(dodano) Preizkus na lastnih slikah', 'tri fotografije in ena grafika', 'pogl. 6')],
    'oddaja': [
        ('naloga.zip s porocilo.ipynb in porocilo.html', 'da', 'mapa oddaja/'), ('Vse lastne datoteke .py', 'dataset, neural_network, helper, train', 'mapa oddaja/'),
        ('Nobenih drugih datotek', 'brez modelov, slik in Worda', 'mapa oddaja/'), ('Odgovori, grafi, slike in komentirana koda v poročilu', 'da', 'vsa poglavja'),
    ],
}

KAJCE = {
    'podatki': [
        ('Kaj pa če bi bile testne fotografije iste kot učne?', 'Ocena bi bila prelepa, ker bi mreža fotografije že poznala. Zato je 100 fotografij odloženih samo za test.'),
        ('Kaj pa če bi bile črte debelejše?', 'V križiščih in ob robu slike bi nastale tako široke luknje, da jih ta majhna mreža ne zapre. Nezapolnjen del bi ostal siv.'),
        ('Zakaj črte niso mehke?', 'Maska mora biti binarna: piksel ali poznamo ali pa ne. Vmesne vrednosti bi zmedle štetje veljavnih pikslov.'),
    ],
    'mreza': [
        ('Kaj pa če uporabim navadno konvolucijo?', 'Črno v luknji bi štela za pravo barvo. Ob robu luknje bi zato dobili pretemne vrednosti.'),
        ('Kaj pa če izpustim normalizacijo 9/s?', 'Ob luknjah bi bile vrednosti prenizke, ker seštejemo manj kot 9 števil.'),
        ('Kaj pa če pod okencem ni nobenega znanega piksla?', 'Rezultat je 0 in piksel ostane luknja. Zapolni se v enem od naslednjih slojev.'),
        ('Kaj pa če odstranim preskočne povezave?', 'Mreža bi zadela približno barvo, robovi in podrobnosti pa bi bili bolj zabrisani.'),
        ('Zakaj maksimum in ne minimum obeh mask?', 'Ker je globoka maska luknjo že zaprla. Z minimumom bi se luknja iz prvih slojev vrnila.'),
    ],
    'ucenje': [
        ('Zakaj napaka gleda samo luknje?', 'Ker znane piksle že imamo. Mreža naj vso moč porabi za tisto, česar ne poznamo.'),
        ('Zakaj so potem barve okolice v izhodu mreže drugačne?', 'Ker tam ni nikoli dobila popravka. To ne moti, saj okolico vzamemo iz izvirne slike.'),
        ('Kaj pa če bi se učila vedno na istih 1024 slikah?', 'Lahko bi si jih zapomnila na pamet (prekomerno prileganje). Zato vsako epoho dobi nove.'),
        ('Zakaj napaka malo skače?', 'Vsaka epoha ima druge slike, nekatere so težje. Pomemben je trend.'),
    ],
    'test': [
        ('Zakaj ne merite na celi sliki?', 'Ker je več kot 90 % pikslov znanih in bi bil rezultat videti boljši, kot je v resnici.'),
        ('Zakaj so luknje malo zamegljene?', 'Možnih je več pravilnih nadaljevanj. Pri napaki L1 je najvarnejši odgovor na sredini možnih, zato so drobne teksture zglajene. V članku to izboljšajo z dodatnimi izgubami.'),
        ('Zakaj primerjava z OpenCV?', 'Številka sama ne pove, ali je dobra. Primerjava s klasičnim postopkom da merilo.'),
    ],
    'foto': [
        ('Zakaj so to tvoje slike iz vaje 2?', 'Navodila jih ne zahtevajo. Uporabljene so, da preverimo mrežo zunaj zbirke DIV2K.'),
        ('Ali mreža zna popraviti prekrito besedilo?', 'Ne zanesljivo. Ne ve, katera črka je bila spodaj, zato nadaljuje samo barve in robove.'),
    ],
}

PRIMER = {
    'podatki': ('imeni `load_dataset` in `data_generator`, prikaz v treh vrsticah, videz lomljenih črt.',
                'testne fotografije so ločene od učnih (primer opozarja „TRAIN-TEST SPLIT!!“), debelina črt je naključna in izbrana z merjenjem.'),
    'mreza': ('imena razredov, zaporedje slojev in število parametrov iz izpisa torchinfo.', 'razredi so napisani po navodilih, dodan je preizkus delne konvolucije na majhnem primeru.'),
    'ucenje': ('klic `nn_train`, slovar history, Adam in hitrost 0,0001.', 'batch 32 namesto 64, 1000 epoh namesto 50, dodani validacija in PSNR.'),
    'test': ('prikaz štirih slik v vrsti.', '10 primerov namesto enega, test na 1000 slikah in primerjava z OpenCV. V primeru teh delov ni.'),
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
    nb = M.extract_notebook_images(); dodatne_slike.vse()
    print('slike iz poročila:', nb)
    D = M.new_doc()
    M.title_page(D, 'Preprosta razlaga za zagovor', 'brez predznanja, s primeri iz življenja')
    M.toc(D, '1-1')

    D.h('Kako uporabljati to gradivo', 1)
    D.p('Poglavja sledijo poročilu. Pri vsakem koraku so ideja s primerom iz življenja, slike z oznako, **kje v poročilu** so, '
        'kontrolni seznam navodil, vprašanja „Kaj pa če …?“ in okvirček **Kaj povem na zagovoru**. Na koncu sta vodič po '
        'poročilu in plonk listek na eni strani.')
    D.table(['Dokument', 'Za kaj je'],
            [['Zagovor_preprosto.docx', 'ta dokument: razumevanje vaje'], ['Zagovor_koda.docx', 'razlaga kode in recepti za prikaz v živo'],
             ['Zagovor_Doslikava.docx', 'podrobna teorija, rezultati in več vprašanj']], 'Kateri dokument uporabiti.', widths=[8, 8])
    D.h('Celotna vaja v 30 sekundah', 2)
    D.note('**Naredili smo program, ki zapolni manjkajoče dele slike.** Na fotografije smo narisali debele črte in s tem izbrisali piksle. Mreža iz okolice '
           'ugane, kaj je bilo pod njimi. Ker smo piksle izbrisali sami, vedno poznamo pravilno rešitev. Posebnost je **delna konvolucija**: računa samo '
           f'z znanimi piksli. Mrežo smo učili 1000 epoh in jo preizkusili na 1000 novih slikah: PSNR v luknjah je {R["psnr"]} dB.')

    # ------------------------------------------------------------------ 1
    D.h('1 Kaj je doslikava', 1)
    D.p('**Doslikava** (angl. *inpainting*) pomeni, da manjkajoči del slike zapolnimo tako, da se ujema z okolico.'.replace('*inpainting*', 'inpainting'))
    D.p('**Primer iz življenja:** restavrator popravlja poškodovano sliko. Razpoko zapolni z barvami in vzorcem okolice. Popolnoma natančno ne ve, kaj je bilo tam, '
        'vendar zadene dovolj dobro, da razpoke skoraj ne opaziš.')
    D.p('Uporaba: odstranjevanje prask s starih fotografij, napisov, žic ali neželenih predmetov.')
    D.table(['Pojem', 'Pomen'], [['izvorna slika', 'cela slika, pravilna rešitev'], ['maska', 'slika iz enic in ničel: 1 = piksel poznamo, 0 = luknja'],
                                 ['maskirana slika', 'slika z luknjami, to dobi mreža'], ['izhod mreže', 'slika, ki jo nariše mreža'],
                                 ['končna slika', 'znani piksli iz izvirnika, luknje iz mreže']], 'Pet slik, ki jih srečaš v poročilu.', widths=[5, 11])
    D.p('**Mali račun:** slika 256 × 256 ima 65.536 pikslov. Luknja povprečno zavzame ' + R['delez'] + ' slike, to je približno ' + R['delez_px'] + ' pikslov.')
    D.note('**Kaj povem na zagovoru:** „Doslikava zapolni manjkajoče piksle glede na okolico. Vhod sta maskirana slika in maska, izhod je barvna slika. '
           'Iz nje uporabim samo piksle v luknjah.“')

    # ------------------------------------------------------------------ 2
    D.h('2 Korak 1: priprava slik in mask', 1)
    D.p('**Primer iz življenja:** učiteljica iz besedila izbriše nekaj besed in učenci jih dopolnijo. Ker je izvirnik njen, rešitev že pozna. Mi brišemo piksle namesto besed.')
    fig(D, 'nb_03_0.jpg', 'Fotografije iz zbirke DIV2K.', 'poglavje 1', 'fotografije so zelo različne, zato se mreža nauči zapolniti različne površine.', 12)
    D.h('Štirje koraki', 2)
    D.numbered(['Iz naključne fotografije izrežemo **sliko 256 × 256**.', 'Na belo masko narišemo naključno lomljeno črto. Tam je vrednost 0.',
                'Sliko **pomnožimo** z masko. Luknja postane črna.', 'Vrednosti delimo z 255, da so med 0 in 1, in kanale postavimo na prvo mesto.'])
    D.table(['barva piksla', 'maska', 'račun', 'rezultat'], [['0,8', '1', '0,8 · 1', '0,8 (ostane)'], ['0,8', '0', '0,8 · 0', '0 (črno, luknja)']], 'Mali račun: množenje z masko.', widths=[4, 3, 4, 5])
    fig(D, 'nb_11_0.jpg', 'Osem učnih primerov.', 'poglavje 2.4', 'zgoraj je pravilna rešitev, na sredini to, kar vidi mreža, spodaj maska. Črna črta na srednji in spodnji sliki je na istem mestu.', 12)
    D.h('Zakaj črte od 6 do 12 pikslov', 2)
    D.p('V notranjosti slike mreža vedno zapre luknjo, široko do 24 pikslov. Težavi sta dve: kjer se križajo debele črte, je luknja širša, tik ob robu slike pa znani piksli pomagajo samo z ene strani. To smo **izmerili pred učenjem** in izbrali debelino, '
        f'pri kateri se to zgodi samo pri približno {R["nezap_2000"]} primerov (tabela v poglavju 2.2 poročila).')
    D.h('Tri skupine slik', 2)
    D.table(['Skupina', 'Primer iz življenja', 'Koliko'],
            [['učna', 'naloge za vajo', '1024 na epoho, vsakič nove'], ['validacijska', 'poskusni test med učenjem', '256, vedno iste'],
             ['testna', 'pravi izpit na koncu', '1000']], 'Učna, validacijska in testna množica.', widths=[4, 7, 5])
    extras(D, 'podatki', '1 in 2')
    D.note('**Kaj povem na zagovoru:** „Iz naključne fotografije DIV2K izrežem 256 × 256 pikslov. Masko naredim z naključnimi debelimi črtami: 1 pomeni znan piksel, 0 luknjo. '
           'Maskirana slika je zmnožek obeh. Testne fotografije so ločene od učnih, da je ocena poštena.“')

    # ------------------------------------------------------------------ 3
    D.h('3 Korak 2: delna konvolucija', 1)
    D.p('To je **najpomembnejša ideja vaje**. **Konvolucija** je majhno okence 3 × 3, ki drsi čez sliko in iz devetih števil izračuna eno novo.')
    D.p('**Težava:** v luknji so ničle. Navadna konvolucija misli, da je tam res črna barva, zato ob luknji dobi premajhne vrednosti.')
    D.p('**Primer iz življenja:** povprečna ocena v redovalnici. Učenec je pisal 5 testov od 9 in vsakič dobil 6. Če manjkajoče teste štejemo kot 0 in delimo z 9, je povprečje 3,3. '
        'Pravilno je deliti samo s 5 testi, ki jih je res pisal. Delna konvolucija naredi prav to.')
    fig(D, 'dodatna_delna_konvolucija.png', 'Mali račun za eno okence.', None, 'pet pikslov je znanih, vsi so 0,6. Pravilno povprečje je 0,6, navadna konvolucija pa da 0,33. Popravek 9/5 rezultat popravi.', 11)
    D.h('Pet korakov', 2)
    D.numbered(['Sliko pomnožimo z masko.', 'Naredimo navadno konvolucijo.', 'Na maski **preštejemo** znane piksle pod okencem (s).',
                '**Nova maska:** če je s vsaj 1, piksel velja za znanega. Luknja se zoži za en piksel z vsake strani.', '**Popravek:** rezultat pomnožimo z 9/s.'])
    fig(D, 'nb_15_0.jpg', 'Navadna in delna konvolucija na isti sliki.', 'poglavje 3.1',
        'pravilen odgovor je povsod 0,6. Navadna konvolucija (druga slika) ob luknji in na robu slike vrne manj. Delna (tretja) ima povsod 0,6, razen tam, kjer je še luknja.', 12)
    D.note('**Kaj povem na zagovoru:** „Delna konvolucija uporabi samo veljavne piksle in rezultat normalizira z 9, deljeno s številom veljavnih. Nato posodobi masko: '
           'piksel postane veljaven, če je bil pod jedrom veljaven vsaj eden. Luknja se zato z vsakim slojem zoži.“')

    # ------------------------------------------------------------------ 4
    D.h('4 Korak 3: cela mreža', 1)
    fig(D, 'arhitektura.png', 'Zgradba mreže iz navodil.', None, 'levo gre slika **navzdol** in je vedno manjša, desno spet **navzgor**. Črtkane puščice so preskočne povezave. V poročilu je ista zgradba v poglavju 3.2.')
    D.p('**Primer iz življenja:** ko popravljaš sestavljanko, se najprej odmakneš in vidiš, da manjka kos neba. Potem se približaš in pogledaš natančne robove. '
        'Pot navzdol je odmik, pot navzgor približevanje, preskočna povezava pa fotografija podrobnosti, ki si jo narediš pred odmikom.')
    D.table(['Del', 'Kaj naredi', 'Izhod'],
            [['enkoder 1', '32 filtrov, korak 1', '32 × 256 × 256'], ['enkoder 2', '64 filtrov, korak 2: pol manjša slika', '64 × 128 × 128'], ['enkoder 3', '128 filtrov, korak 2', '128 × 64 × 64'],
             ['enkoder 4', '128 filtrov, korak 2, vidi največ okolice', '128 × 32 × 32'], ['dekoder 3', 'poveča, doda podrobnosti, 64 filtrov', '64 × 64 × 64'],
             ['dekoder 2', 'poveča, doda podrobnosti, 32 filtrov', '32 × 128 × 128'], ['izhod', 'poveča, doda podrobnosti, 3 barvni kanali', '3 × 256 × 256']], 'Pot slike skozi mrežo.', widths=[3, 8.5, 4.5], size=10)
    D.h('Kako se luknja zapira', 2)
    fig(D, 'nb_20_0.jpg', 'Maska za vsakim slojem.', 'poglavje 3.3', 'črna črta je od leve proti desni vedno tanjša. Na izhodu je maska povsem bela: vsi piksli so zapolnjeni.')
    D.p('V globini je slika osemkrat manjša. En piksel tam pomeni 8 pikslov izvirnika, zato se luknja zapira veliko hitreje.')
    D.h('Gradniki v enem stavku', 2)
    D.bullets(['**Korak (stride) 2:** okence preskakuje po dva piksla, zato je slika pol manjša.', '**Padding 1:** doda rob, da se velikost ne zmanjša po nepotrebnem.',
               '**BatchNorm:** števila uravna na podobno velikost, da je učenje stabilnejše.', '**ReLU:** negativna števila postavi na 0.',
               '**UpSample:** vsak piksel ponovi v kvadratu 2 × 2.', '**Konkatenacija:** dva kupa kanalov zloži enega na drugega (128 + 128 = 256).', '**Sigmoida:** stisne vrednosti med 0 in 1, da so veljavne barve.'])
    fig(D, 'dodatna_upsample.png', 'UpSample 2 ×.', None, 'nič novega se ne izračuna, vsaka vrednost se samo ponovi štirikrat.', 9)
    fig(D, 'dodatna_zdruzena_maska.png', 'Združena maska.', None, 'z maksimumom luknja ostane zaprta. Če bi zahtevali obe maski, bi se vrnila.')
    extras(D, 'mreza', '3')
    D.note('**Kaj povem na zagovoru:** „Mreža je zmanjšan U-Net. Namesto MaxPool uporablja korak 2, navzgor pa UpSample. Tri preskočne povezave vrnejo podrobnosti. '
           'Maski pri združevanju povežem z maksimumom v eno, kar navodila dovolijo. Ima 427.875 parametrov, enako kot v primeru.“')

    # ------------------------------------------------------------------ 5
    D.h('5 Korak 4: učenje', 1)
    D.numbered(['Mreži pokažemo paket **32 slik z luknjami**.', 'Nariše svoj predlog.', 'V luknjah ga primerjamo z izvirnikom in izračunamo **napako (loss)**.', 'Vsako utež malo popravimo v smer, ki napako zmanjša.'])
    D.p('**Primer iz življenja:** met na koš. Vržeš, vidiš, da si zgrešil v levo, in naslednjič popraviš.')
    D.p(f'**Epoha** je 1024 slik, torej 1024 / 32 = **32 korakov**. V 1000 epohah je to 32.000 korakov. Na grafični kartici je trajalo {R["cas"]}.')
    D.h('Napaka L1 samo v luknji', 2)
    D.table(['piksel', 'izvirnik', 'mreža', 'luknja?', 'šteje'], [['A', '0,8', '0,7', 'da', '0,1'], ['B', '0,5', '0,8', 'da', '0,3'], ['C', '0,4', '0,9', 'ne', '0 (ni pomembno)']],
            'Mali račun za en barvni kanal.', widths=[2.5, 3, 3, 3, 4.5])
    D.p('Napaka je (0,1 + 0,3) / 2 = **0,2**. Piksel C ne šteje, ker ga že poznamo. Pri barvni sliki se seštejejo napake vseh treh kanalov, zato je številka na grafu trikrat večja od povprečne napake enega kanala.')
    fig(D, 'nb_26_0.jpg', 'Napaka in PSNR med učenjem.', 'poglavje 4.2', UCENJE_POGLEJ)
    extras(D, 'ucenje', '4')
    D.note('**Kaj povem na zagovoru:** „Učila sem 1000 epoh z Adamom, hitrostjo 0,0001 in paketi po 32 slik. Izguba je L1 samo v luknjah. Po vsaki epohi sem na 256 validacijskih '
           'slikah izmerila napako in PSNR. Končni model ima najnižjo validacijsko napako.“')

    # ------------------------------------------------------------------ 6
    D.h('6 Korak 5: test', 1)
    fig(D, 'nb_28_0.jpg', 'Prvih pet testnih slik.', 'poglavje 5.1', DESET_POGLEJ[0], 15)
    fig(D, 'nb_28_1.jpg', 'Drugih pet testnih slik.', 'poglavje 5.1', DESET_POGLEJ[1], 15)
    D.h('Tri metrike', 2)
    D.table(['Metrika', 'Po domače', 'Boljše'], [['L1', 'za koliko se v povprečju razlikuje barva', 'manj'], ['PSNR', 'ista ideja v decibelih, velike napake kaznuje bolj', 'več'],
                                                 ['SSIM', 'ali se ujemajo robovi in vzorec, največ 1', 'več']], 'Izbrane metrike.', widths=[3, 10, 3])
    fig(D, 'dodatna_psnr.png', 'Kaj pomenijo decibeli.', None, 'manjša napaka pomeni več decibelov. Če se napaka razpolovi, je PSNR višji za približno 6 dB.', 11)
    D.table(['Metoda', 'L1', 'PSNR [dB]', 'SSIM'], TABELA_TEST, 'Rezultat na 1000 slikah, samo luknje (povprečje ± standardni odklon).', widths=[5, 4, 3.5, 3.5], size=10)
    D.p('**Standardni odklon** pove, koliko se slike razlikujejo med seboj. Na gladkem nebu je doslikava lahka, na listju ali travi pa težka, zato je odklon velik.')
    fig(D, 'nb_33_0.jpg', 'Porazdelitev metrik.', 'poglavje 5.3', PORAZDELITEV_POGLEJ)
    fig(D, 'nb_35_0.jpg', 'Trije najslabši primeri.', 'poglavje 5.4', NAJSLABSI_POGLEJ, 9)
    extras(D, 'test', '5')
    D.note(f'**Kaj povem na zagovoru:** „{R["test_povem"]}“')

    # ------------------------------------------------------------------ 7
    D.h('7 Dodatek: lastne fotografije', 1)
    D.p('Navodila tega ne zahtevajo. Mreža se je učila samo na izrezih DIV2K, tukaj pa dobi cele slike drugega izvora in druge velikosti.')
    for f in FOTO:
        fig(D, f['slika'], f['naslov'], 'poglavje 6', f['poglej'])
    fig(D, 'nb_39_0.jpg', 'Povečani izseki.', 'poglavje 6', IZSEK_POGLEJ)
    extras(D, 'foto', '6')
    D.note('**Kaj povem na zagovoru:** „' + R['foto_povzetek'] + '“')

    # ------------------------------------------------------------------ 8
    D.h('8 Vodič po poročilu', 1)
    D.table(['Poglavje', 'Kaj pokažeš', 'Kaj poveš'],
            [['1 Zbirka DIV2K', 'izpis in fotografije', '700 / 100 / 100, brez prekrivanja'], ['2 Slike in maske', 'osem primerov, tabela debelin', 'maska 1 = znano, 0 = luknja'],
             ['3.1 Delna konvolucija', 'majhen primer s številkami', 'samo znani piksli, popravek 9/s'], ['3.2 Mreža', 'izpis torchinfo', 'zmanjšan U-Net, 427.875 uteži'],
             ['3.3 Maska', 'šest slik maske', 'luknja se z vsakim slojem zoži'], ['4 Učenje', 'tabela in grafa', 'Adam, 0,0001, L1 v luknji, 1000 epoh'],
             ['5 Test', '10 slik, tabela s 1000 slikami', f'PSNR {R["psnr"]} dB, SSIM {R["ssim"]}'], ['6 Fotografije', 'končne slike in izseki', 'kje deluje in kje ne'],
             ['7 Zaključek', 'zadnje točke', 'povzetek in izboljšave']], 'Kaj pokazati in povedati.', widths=[4, 5.5, 6.5], size=10)
    extras(D, 'oddaja', '7 (prikaz v živo)')

    D.h('9 Kratka vprašanja in odgovori', 1)
    M.qa(D, [
        ('Kaj je maska?', 'Slika iz enic in ničel. 1 = piksel poznamo, 0 = luknja.'),
        ('Zakaj umetne luknje?', 'Ker poznamo izvirnik in lahko izračunamo napako. Primerov lahko naredimo poljubno mnogo.'),
        ('V čem se delna konvolucija razlikuje od navadne?', 'Upošteva samo veljavne piksle, rezultat popravi z 9/s in posodobi masko.'),
        ('Kako se spreminja maska?', 'Piksel postane veljaven, če je pod jedrom vsaj en veljaven. Luknja se po robovih krči.'),
        ('Zakaj 9/s?', 'Ker je v vsoti samo s namesto 9 vrednosti. Brez popravka bi bil rezultat premajhen.'),
        ('Ali se jedro iz enic uči?', 'Ne. Samo šteje.'),
        ('Kaj naredi korak 2?', 'Sliko razpolovi, podobno kot MaxPool v vaji 2.'),
        ('Čemu služijo preskočne povezave?', 'Vrnejo podrobnosti, ki se pri zmanjševanju izgubijo.'),
        ('Zakaj je na koncu sigmoida?', 'Ker so barve med 0 in 1.'),
        ('Zakaj izguba samo v luknji?', 'Drugje sliko že poznamo.'),
        ('Zakaj je izhod mreže zunaj luknje čudnih barv?', 'Tam se ni učila. Te piksle zamenjamo z izvirnimi.'),
        ('Kako je izbran končni model?', f'Po najnižji validacijski napaki (epoha {R["best"]}), brez gledanja testnih slik.'),
        ('Kje se mreža zmoti?', 'Pri drobni teksturi, tankih črtah in besedilu, ki jih luknja prekine.'),
        ('Kako bi jo izboljšali?', 'Večja mreža (pravi U-Net iz vaje 2 z delno konvolucijo), dodatni izgubi iz članka (perceptual in style) in daljše učenje.')])

    D.h('10 Plonk listek', 1)
    D.table(['kaj', 'vrednost'],
            [['naloga', 'zapolni luknje v sliki glede na okolico'], ['fotografije', 'DIV2K: 700 učnih, 100 validacijskih, 100 testnih'], ['slika', '256 × 256, RGB, vrednosti 0–1'],
             ['maska', '1 = znano, 0 = luknja; lomljena črta, debelina 6–12'], ['delna konvolucija', 'conv(x · m) · 9/s · m’,  m’ = (s > 0)'],
             ['mreža', '32, 64, 128, 128 navzdol; 64, 32, 3 navzgor; sigmoida'], ['uteži', '427.875'], ['učenje', 'Adam, 0,0001, batch 32, 1000 epoh × 1024 slik'], ['izguba', 'L1 samo v luknji'],
             ['čas učenja', R['cas']], ['končni model', f'epoha {R["best"]}, najnižja validacijska napaka'], ['test', '10 slik za ogled, 1000 za statistiko'], ['L1', R['l1_std']],
             ['PSNR', R['psnr_std'] + ' dB'], ['SSIM', R['ssim_std']], ['OpenCV (Telea)', R['telea']]],
            'Vse pomembne številke.', widths=[4, 12], size=11)
    D.note('**Zaključni stavek:** „' + ZAKLJUCNI_STAVEK + '“')
    M.finish(D, M.HERE / 'Zagovor_preprosto.docx')


if __name__ == '__main__':
    build()
