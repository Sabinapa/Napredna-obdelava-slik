"""Številke in razlage rezultatov za Word dokumente (iz izvedenega porocilo.ipynb)."""

R = dict(iou='0,777', dice='0,846', iou_std='0,777 ± 0,241', dice_std='0,846 ± 0,211', ozadje='93 %', cas='približno 1 uro in 36 minut', best=988, pisav=24,
         foto_povzetek='Na fotografijah mreža najde večino velikih in kontrastnih napisov, na primer UMORKE in ZA VSAK OKUS. Drobne napise spregleda, po pomoti pa '
                       'označi nekatere oblike, podobne črkam, na primer krajec klobuka. Prava besedila so drugačna od umetnih, temu pravimo domenski razkorak.')

UCENJE_POGLEJ = ('levi graf pada, kar pomeni vse manj napak. Modra (učna) in oranžna (validacijska) črta sta skoraj skupaj, zato se mreža ni učila na pamet. '
                 'Srednji graf se začne že pri 0,93, ker je toliko ozadja. Desni graf (IoU) bolje pokaže, kdaj mreža res začne najti besedilo.')
UCENJE_OPIS = ['Validacijska natančnost je že na začetku približno 0,93, IoU pa skoraj 0: mreža takrat skoraj vse označi kot ozadje.',
               'Napaka najhitreje pada v prvih 100 epohah, nato počasneje.',
               'Učna in validacijska napaka sta skoraj enaki, zato ni znakov prekomernega prileganja.',
               'Povprečni validacijski IoU zraste z 0,73 (epohe 401–500) na 0,78 (epohe 901–1000). Ob koncu se še rahlo izboljšuje.']
TABELA_EPOHE = [['1', '0,6358', '0,5755', '0,9292', '0,013'], ['10', '0,3909', '0,3944', '0,9332', '0,009'], ['100', '0,1070', '0,1119', '0,9627', '0,452'],
                ['300', '0,0625', '0,0763', '0,9739', '0,666'], ['500', '0,0465', '0,0489', '0,9834', '0,741'], ['1000', '0,0402', '0,0412', '0,9867', '0,791']]

TABELA_TEST = [['po 100 epohah', '0,472 ± 0,299', '0,580 ± 0,306'], ['po 300 epohah', '0,690 ± 0,254', '0,783 ± 0,225'],
               ['po 500 epohah', '0,741 ± 0,250', '0,821 ± 0,219'], ['po 1000 epohah', '0,781 ± 0,225', '0,853 ± 0,191'],
               ['**končni model (epoha 988)**', '**0,777 ± 0,241**', '**0,846 ± 0,211**']]
TABELA_KONTRAST = [['najnižji (0,00–0,10)', '0,618'], ['nižji (0,10–0,17)', '0,758'], ['višji (0,17–0,27)', '0,836'], ['najvišji (0,27–0,82)', '0,895']]
TEST_POGLEJ = [
    'večina stolpcev je na desni, torej je večina slik dobro rešena. Majhen stolpec čisto levo so slike, na katerih mreža besedila skoraj ne najde. Te znižajo povprečje.',
    'od leve proti desni so maske večinoma vse bolj podobne pravi. Slika 1 je težka, ker so črke podobne asfaltu, sliki 3 in 4 pa sta rešeni skoraj popolno.',
    'na prvih treh slikah so črke skoraj enake barve kot ozadje. Na zadnji (212) je črka vidna, a jo končni model zgreši, model po 1000 epohah pa delno najde.']
TEST_OPIS = ['Mediana IoU je 0,872 in je višja od povprečja, ker povprečje znižuje manjši del slabih slik.', 'IoU nad 0,9 ima 42,8 % slik, pod 0,5 pa 13,5 %.',
             'Modela iz epoh 988 in 1000 sta skoraj enaka. Drugi ima na testu za 0,004 višji IoU, prvi pa nižjo validacijsko napako. Izbran je prvi, ker testnih slik ne smemo uporabiti za izbiro modela.',
             'Kontrast močno vpliva na rezultat: v četrtini slik z najnižjim kontrastom je IoU 0,618, v četrtini z najvišjim 0,895.',
             'Na 300 slikah brez besedila mreža pri 35,3 % slik označi vsaj en piksel, pri 12,7 % več kot 150 pikslov (lažne zaznave).']

TABELA_PRIMERJAVA = [['učenje brez učinkov', '0,930 ± 0,115', '0,220 ± 0,377'], ['učenje z učinki (končni model)', '0,820 ± 0,216', '0,777 ± 0,241']]
PRIMERJAVA_OPIS = ['Prvi model je boljši na slikah brez učinkov, na slikah z učinki in na fotografijah pa skoraj odpove.',
                   'Najverjetnejša razlaga je bližnjica pri učenju: mreža se je zanašala na vedno podobno ostrino umetno dodanih črk.',
                   'Popravek ima ceno: končni model je slabši tudi na lažjih slikah brez učinkov (0,820 proti 0,930), na fotografijah pa označi več ozadja.',
                   'Učinki kamere in enobarvna tekstura črk so bili dodani hkrati, zato prispevek vsakega posebej ni izmerjen.',
                   'Fotografije niso bile uporabljene za učenje, so pa vplivale na izbiro popravka. Zato niso povsem neodvisen test.']
PRIMERJAVA_POGLEJ = ('srednji stolpec (prvi model) je skoraj povsem črn, desni (končni model) pa kaže naslove, avtorja in velik del napisa „ZA VSAK OKUS“. '
                     'Na umetnih slikah z učinki je IoU zrasel z 0,220 na 0,777.')

FOTO = [
    dict(slika='nb_37_0.jpg', naslov='Fotografija 1: knjigi.', kje='Fotografija 1',
         poglej='najdena je večina črk v naslovih „UMORKE“, številka 2 in „G. T. KARBER“. Prva črka U je označena le delno, podnaslov manjka. Napačno sta označena krajca klobukov.',
         razlaga='Najdeni so večina naslovov, številka 2 in avtor. Prva črka U in črka O sta nepopolni, podnaslov ni najden. Napačno so označeni krajca klobukov, deli plaščev, vogala rdeče knjige in vzorec odeje, ker so to večinoma enobarvne ploskve z ostrim robom.'),
    dict(slika='nb_39_0.jpg', naslov='Fotografija 2: škatla.', kje='Fotografija 2',
         poglej='bel napis „MAKE AND COLLECT ALL 6!“ je najden dobro, „MOKOJI“ in „CROCHET KIT“ delno, „MAKE YOUR OWN“ skoraj nič. Okrasni križci so označeni po pomoti.',
         razlaga='Kontrast razlik ne pojasni, saj ima najbolje najden bel napis na modri podlagi celo manjši kontrast od drugih. „MAKE YOUR OWN“ in „MOKOJI“ imata obrobo, kakršne v učnih slikah ni bilo, za „BLIND BOX“ in „CROCHET KIT“ pa vzroka ne poznamo. Okrasni križci so po velikosti in enotni barvi podobni črkam.'),
    dict(slika='nb_41_0.jpg', naslov='Fotografija 3: trgovina.', kje='Fotografija 3',
         poglej='večinoma sta najdena „ZA VSAK OKUS“ in navpični „Mercator“ na vratih. Drobni napisi na policah večinoma niso.',
         razlaga='Fotografija je najtežja: veliko drobnih predmetov, poševni in oddaljeni napisi. Nekaj polic in delov stropa je označenih po pomoti.'),
    dict(slika='nb_41_1.jpg', naslov='Fotografija 3: izrez z napisi.', kje='Fotografija 3',
         poglej='„ZA VSAK OKUS“ je v večjem delu najden, od „SLADKE DOBROTE“ so označeni samo delčki.',
         razlaga='Izrez da na istem delu podoben rezultat kot cela fotografija, ker je izhod piksla odvisen samo od njegove bližnje okolice.'),
    dict(slika='nb_43_0.jpg', naslov='Dodatni primer: božična srečka (digitalna grafika).', kje='Dodatni primer',
         poglej='vsi glavni napisi so najdeni skoraj v celoti, vsaj delno tudi strešice. Napačno so označeni deli črtastega okvirja.',
         razlaga='To ni fotografija, ampak grafika z ostrimi, enobarvnimi črkami. Strešic v učnih slikah ni bilo, mreža pa jih vseeno vsaj delno označi.'),
]

OMEJITVE = ['**Drobno in nizkokontrastno besedilo:** mreža ga pogosto spregleda.', '**Lažni zadetki:** krajec klobuka, križci in črtast okvir so na majhnem območju podobni črkam. Pomagalo bi več slik brez besedila z motečimi oblikami.',
            '**Omejeno receptivno polje (približno 100 pikslov):** pri zelo velikih črkah mreža ne vidi cele črke. Pomagala bi globlja mreža.',
            '**Umetni podatki:** ni perspektive, senc, obrob črk in strešic. Pomagale bi dodatne vrste besedila in ročno označene fotografije.',
            '**Učenje se ob koncu še rahlo izboljšuje:** daljše učenje bi verjetno prineslo malo boljši rezultat.']
ZAKLJUCNI_STAVEK = ('Mreža U-Net, naučena samo na umetnih slikah, na 1000 novih slikah doseže IoU 0,777 in Dice 0,846. Na fotografijah najde večino velikih napisov, '
                    'zmoti pa se pri drobnem besedilu in pri oblikah, podobnih črkam. Največ je prinesla večja raznolikost učnih slik.')

# Pričakovani izidi so iz dejanskega zagona receptov (python zagovor/recepti.py).
RECEPTI_OPIS = {
    'nova_slika': ('Druga testna slika', 'tri slike: vhod, prava maska in napoved. Pri sliki 123 je IoU 0,773 in Dice 0,872. Manjka del prvih črk, ki so slabo vidne na ozadju.'),
    'besedilo': ('Svoje besedilo na sliki', 'mreža lepo označi napis „FERI 2026“. Besedilo v narekovajih lahko zamenjaš, uporabi črke brez strešic, ker jih cv2.putText ne podpira.'),
    'fotografija': ('Druga fotografija', 'štiri slike v vrsti: fotografija, maska, verjetnost in rdeča oznaka. Fotografijo daj v mapo slike. Če ime datoteke ni pravilno, OpenCV javi napako.'),
    'velikost': ('Vpliv velikosti fotografije', 'tri vrstice. Pri daljši stranici 800 je „ZA VSAK OKUS“ najden najbolj celovito, ker so črke takrat bliže velikosti iz učenja. Napis „Mercator“ pa najde samo pri 1600.'),
    'prag': ('Sprememba praga 0,5', 'pri sliki 123 so IoU po vrsti 0,667, 0,765, 0,773, 0,727 in 0,541. Najboljši je prag 0,5. Prenizek prag označi preveč, previsok premalo.'),
    'epohe': ('Napredek med učenjem', 'pri sliki 123 IoU raste: 0,49, 0,65, 0,72 in 0,85. Pri sliki 200 sta 500 in 1000 epoh skoraj enaka (0,93 in 0,92).'),
    'ucenje': ('Kratko učenje v živo', 'pet vrstic, skupaj približno 45 sekund. Napaka pade z 0,59 na 0,34, IoU pa ostane skoraj 0. Tako kratko učenje pokaže samo potek. Shranjenega modela ne spremeni.'),
    'metriki': ('Ročni izračun IoU in Dice', 'IoU 0,5 in Dice 0,667. Račun lahko preveriš na papirju: skupna piksla sta 2, unija ima 4.'),
}
