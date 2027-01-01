"""Številke in razlage rezultatov za Word dokumente (iz izvedenega porocilo.ipynb)."""

R = dict(psnr='25,69', ssim='0,691', l1_std='0,0444 ± 0,0316', psnr_std='25,69 ± 7,11', ssim_std='0,691 ± 0,175', telea='L1 0,0497, PSNR 25,06 dB, SSIM 0,664',
         cas='približno 1 uro in pol', best=993, delez='7 %', delez_px='4500', nezap_2000='1 %', testov=64,
         test_povem='Mrežo sem preizkusila na 1000 slikah iz fotografij, ki jih pri učenju ni videla. V luknjah ima L1 0,044, PSNR 25,69 dB in SSIM 0,691. '
                    'V povprečju je malo boljša od klasičnega postopka OpenCV, boljša je na približno 80 % slik. Najslabša je pri tankih vejah in listju, '
                    'na čisto gladkih površinah pa je malo boljši OpenCV.',
         foto_povzetek='Mreža deluje tudi na mojih slikah, ki niso iz zbirke DIV2K. Gladke površine zapolni dobro, drobne podrobnosti zamegli. Prekritih črk ne obnovi, '
                       'ker ne ve, kaj je pisalo.')

UCENJE_POGLEJ = ('levo napaka pada, desno PSNR raste. Oboje je najhitrejše v prvih 100 epohah. Oranžna (validacijska) črta ni slabša od modre (učne), '
                 'zato se mreža ni učila na pamet. Bleda črta so prave vrednosti, močna pa drseče povprečje.')
UCENJE_OPIS = ['Povprečna validacijska napaka pade z 0,1452 (epohe 401–500) na 0,1389 (epohe 901–1000), torej se mreža ob koncu še malo izboljšuje.',
               'Validacijska napaka je skoraj ves čas malo nižja od učne, zato ni znakov prekomernega prileganja. Možna razloga: učna napaka je povprečje med epoho, ko se uteži še '
               'spreminjajo in BatchNorm uporablja statistiko paketa, validacijske fotografije pa so lahko nekoliko lažje.',
               'Učna krivulja bolj niha, ker so slike v vsaki epohi druge.']
TABELA_EPOHE = [['1', '0,6334', '0,4258', '12,22', '15,48'], ['10', '0,2491', '0,2295', '20,00', '20,71'], ['50', '0,1854', '0,1723', '22,60', '23,17'],
                ['100', '0,1746', '0,1621', '23,09', '23,63'], ['300', '0,1623', '0,1487', '23,95', '24,60'], ['500', '0,1515', '0,1475', '24,61', '24,73'],
                ['1000', '0,1420', '0,1383', '24,96', '25,44']]
TABELA_DEBELINA = [['6–10', '6,2 %', '0,6 %'], ['**6–12 (izbrano)**', '**6,8 %**', '**1,2 %**'], ['6–14', '7,5 %', '2,5 %'], ['6–16', '8,1 %', '5,0 %']]

DESET_POGLEJ = [
    'primerjaj prvi in zadnji stolpec. Na temni steni (slika 1) črte skoraj ni več videti. Ornament in listje (sliki 1 in 3) sta v luknji zglajena, '
    'napisa „1000 €“ (slika 4) pa mreža ne more uganiti. V četrtem stolpcu je okolica napačnih barv, ker se mreža tam ni učila.',
    'kožuh (slika 8) in nebo (slika 9) sta zapolnjena skoraj neopazno. Na kamnu (slika 7) je v luknji gladka lisa, ker drobna tekstura manjka.']
TABELA_TEST = [['povprečna barva', '0,1335 ± 0,0730', '17,60 ± 6,71', '0,419 ± 0,214'], ['OpenCV (Telea)', '0,0497 ± 0,0352', '25,06 ± 7,92', '0,664 ± 0,188'],
               ['mreža po 50 epohah', '0,0563 ± 0,0318', '23,33 ± 5,22', '0,584 ± 0,145'], ['mreža po 100 epohah', '0,0530 ± 0,0318', '23,81 ± 5,57', '0,622 ± 0,155'],
               ['mreža po 300 epohah', '0,0483 ± 0,0321', '24,77 ± 6,32', '0,663 ± 0,168'], ['mreža po 500 epohah', '0,0481 ± 0,0312', '24,74 ± 6,18', '0,671 ± 0,168'],
               ['mreža po 1000 epohah', '0,0446 ± 0,0315', '25,65 ± 7,02', '0,692 ± 0,174'],
               ['**končni model (epoha 993)**', '**0,0444 ± 0,0316**', '**25,69 ± 7,11**', '**0,691 ± 0,175**']]
TEST_OPIS = ['Končni model je v povprečju boljši od OpenCV po vseh treh metrikah in na približno 80 % slik. Prednost ni velika.',
             'Po 50 in 100 epohah je bila mreža slabša od OpenCV po vseh treh metrikah, po PSNR pa še po 300 in 500. Dolgo učenje je bilo potrebno.',
             'Modela iz epoh 993 in 1000 sta praktično enaka. Izbran je tisti z nižjo validacijsko napako, ker testnih slik ne smemo uporabiti za izbiro.',
             'Pri 11 od 1000 slik ostane majhen del luknje nezapolnjen. Pri desetih je to tik ob robu slike, kjer znani piksli pridejo samo z ene strani, pri eni pa v notranjosti.']
PORAZDELITEV_POGLEJ = ('PSNR in SSIM sta boljša bolj desno, L1 bolj levo. Modri stolpci (mreža) so večinoma na boljši strani sivih (OpenCV). '
                       'Čisto na najboljšem koncu je več sivih: to so zelo gladke slike, kjer je OpenCV skoraj popoln.')
TABELA_PODROBNOSTI = [['najmanj', '35,63', '**36,27**'], ['manj', '**26,59**', '25,35'], ['več', '**22,35**', '21,18'], ['največ', '**18,19**', '17,43']]
NAJSLABSI_POGLEJ = ('tanke veje in listi pred svetlim nebom (PSNR 10,8, 12,7 in 13,0 dB). Temno in svetlo se hitro izmenjujeta, zato mreža nariše zamegljeno mešanico obeh barv.')

FOTO = [
    dict(slika='nb_37_0.jpg', naslov='Fotografija 1: knjigi.',
         poglej='rob knjig in klobuka je večinoma povezan, deli črk v naslovu UMORKE in drobni napisi pa so zabrisani.',
         razlaga='Najtežja slika (14,79 dB). Ima veliko ostrih prehodov med temnim in svetlim, črte pa so blizu skupaj. Na enem križišču ostane majhen siv, nezapolnjen del.'),
    dict(slika='nb_37_1.jpg', naslov='Fotografija 2: škatla.',
         poglej='v končni sliki črte skoraj izginejo. Sled ostane na belem ozadju in pri črki v besedi BLIND.',
         razlaga='Najboljši rezultat (26,02 dB), ker so površine večinoma gladke. Pletenina je v luknjah zglajena.'),
    dict(slika='nb_37_2.jpg', naslov='Fotografija 3: trgovina.',
         poglej='strop in stena sta zapolnjena dobro, izdelki na policah pa so na mestih črt zamegljeni.',
         razlaga='Na policah je veliko drobnih pisanih predmetov, zato je PSNR samo 16,94 dB. Od daleč napaka ni zelo opazna, v povečanem izseku pa je.'),
    dict(slika='nb_37_3.jpg', naslov='Dodatni primer: božična srečka (digitalna grafika).',
         poglej='nebo, sneg in rdeča površina so zapolnjeni lepo, napis „PODRGNI IN PREIZKUSI SREČO“ pa ima poškodovane črke.',
         razlaga='To ni fotografija, ampak grafika (20,59 dB). Enobarvne ploskve so lahke. Bele zvezdice v luknjah manjkajo, črk mreža ne obnovi.')]
IZSEK_POGLEJ = ('zgoraj so luknje, spodaj rezultat. Pri škatli je rob kapuce lepo povezan, pri srečki pa zgornji rob rdeče ploskve ni povsem raven. '
                'Na policah ostanejo zamegljene lise, pri knjigah pa je spodaj desno majhen siv del, kjer je luknja preširoka.')
TABELA_FOTO = [['knjigi', '0,0987', '14,79', '0,551', '13,83', '0,485'], ['škatla', '0,0294', '26,02', '0,774', '25,00', '0,751'],
               ['trgovina', '0,0932', '16,94', '0,568', '16,17', '0,499'], ['božična srečka', '0,0414', '20,59', '0,748', '19,51', '0,734']]

OMEJITVE = ['**Širina luknje:** v notranjosti slike mreža vedno zapre le luknje do 24 pikslov, tik ob robu do približno 8. Pomagala bi globlja mreža, na primer celoten U-Net iz vaje 2 z delnimi konvolucijami.',
            '**Drobna tekstura je zglajena:** izguba L1 nagradi vrednost na sredini možnih odgovorov (mediano). V članku to izboljšajo izgube perceptual, style in total variation.',
            '**Besedila mreža ne obnovi:** nadaljuje barve in robove, črk pa ne pozna.',
            '**Ozek preizkus:** luknje so samo črte, debele 6–12 pikslov. Za večje madeže rezultati ne veljajo.',
            '**Metrike primerjajo z izvirnikom:** smiselna, a drugačna doslikava dobi slabo oceno.',
            '**Učenje se ob koncu še malo izboljšuje:** daljše učenje bi verjetno prineslo nekoliko boljši rezultat.']
ZAKLJUCNI_STAVEK = ('Majhna mreža z delno konvolucijo na 1000 novih slikah v luknjah doseže PSNR 25,69 dB in SSIM 0,691, malo več kot klasični postopek OpenCV. '
                    'Gladke površine in robove zapolni dobro, drobno teksturo pa zgladi.')

# Pričakovani izidi so iz dejanskega zagona receptov (python zagovor/recepti.py).
RECEPTI_OPIS = {
    'nova_slika': ('Druga testna slika', 'pet slik v vrsti, na njih so temni okrogli sadeži. Pri sliki 123 so L1 0,039, PSNR 22,86 dB in SSIM 0,722.'),
    'svoja_maska': ('Svoja maska z napisom', 'čez sliko sta napis FERI in poševna črta. V končni sliki oba skoraj izgineta. Besedilo in koordinati lahko zamenjaš.'),
    'debelina': ('Vpliv širine luknje', 'štiri slike. Širini 8 in 16 sta zapolnjeni. Pri 28 ostane v sredini tanka siva črta, pri 50 pa širok siv pas: do tja podatek o znanih pikslih ne pride.'),
    'epohe': ('Napredek med učenjem', 'pet slik. Razlike so majhne (22,5 do 22,8 dB) in ne naraščajo enakomerno. Napredek se vidi šele v povprečju 1000 slik (poglavje 5.3).'),
    'fotografija': ('Lastna fotografija z drugo masko', 'tri slike v vrsti. Novo fotografijo daj v mapo slike. Če ime datoteke ni pravilno, OpenCV javi napako.'),
    'opencv': ('Primerjava z OpenCV', 'pri sliki 123 ima OpenCV 22,37 dB, mreža 22,86 dB. Na pogled je razlika majhna.'),
    'ucenje': ('Kratko učenje v živo', 'pet vrstic, skupaj približno 20 sekund (prva epoha je najpočasnejša). Napaka pade z 0,57 na 0,30, PSNR zraste s 13,4 na 18,6 dB. Shranjenega modela ne spremeni.'),
    'rocno': ('Ročni račun delne konvolucije', 'navadna vrne 0,333, delna 0,6. Račun lahko preveriš na papirju: 5 · 0,6 / 9 = 0,333 in 0,333 · 9/5 = 0,6.'),
}
