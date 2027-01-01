# Vaja 3 – Doslikava slik z delno konvolucijo

Zmanjšana mreža U-Net zapolni manjkajoče dele slike. Uči se na umetnih primerih: na izreze fotografij DIV2K narišemo
debele črte (luknje), zato pravilno rešitev vedno poznamo. **Delna konvolucija** računa samo z znanimi piksli, luknja pa se
z vsakim slojem zoži. Izhodišče je članek Liu in sod., [*Image Inpainting for Irregular Holes Using Partial Convolutions*](https://arxiv.org/abs/1804.07723).

## Rezultati

1000 umetnih testnih slik iz fotografij, ki jih mreža pri učenju ni videla. Metrike so izračunane **samo v luknjah** (povprečje ± standardni odklon):

| Metoda | L1 | PSNR [dB] | SSIM |
|---|---|---|---|
| povprečna barva | 0,1335 ± 0,0730 | 17,60 ± 6,71 | 0,419 ± 0,214 |
| OpenCV (Telea) | 0,0497 ± 0,0352 | 25,06 ± 7,92 | 0,664 ± 0,188 |
| mreža po 50 epohah | 0,0563 ± 0,0318 | 23,33 ± 5,22 | 0,584 ± 0,145 |
| mreža po 1000 epohah | 0,0446 ± 0,0315 | 25,65 ± 7,02 | 0,692 ± 0,174 |
| **končni model** (epoha 993, najnižja validacijska napaka) | **0,0444 ± 0,0316** | **25,69 ± 7,11** | **0,691 ± 0,175** |

Mreža je boljša od OpenCV na približno 80 % slik. Gladke površine in večje robove zapolni dobro, drobno teksturo zgladi,
prekritega besedila pa ne obnovi. V notranjosti slike vedno zapre luknje, široke do 24 pikslov, tik ob robu pa le ožje.

## Kje je kaj

| Pot | Vsebina |
|---|---|
| `navodila/` | navodila profesorja |
| `zapiski/report.ipynb` | primer poročila (izhodišče, ni na GitHubu) |
| `porocilo.ipynb`, `porocilo.html` | **poročilo** (zvezek in izvoz HTML) |
| `dataset.py` | fotografije, naključne maske, generator primerov |
| `neural_network.py` | delna konvolucija, mreža, izguba, učenje, uporaba na poljubni sliki |
| `helper.py` | metrike L1, PSNR in SSIM, metode za primerjavo, ovrednotenje |
| `train.py` | celotno učenje |
| `slike/` | slike za dodatni preizkus |
| `models/` | naučeni modeli in zgodovina učenja |
| `logs/` | izpis učenja |
| `tests/` | avtomatski testi |
| `zagovor/` | gradivo za zagovor (Word) in skripte, ki ga ustvarijo |
| `oddaja/naloga.zip` | datoteka za oddajo (ni na GitHubu) |

## Zagon

1. Pripravi okolje po navodilih v [glavnem README](../README.md).
2. Zbirko DIV2K pripravi po navodilih [vaje 2](../semanticna-segmentacija/README.md). Koda jo najprej išče v `datasets/DIV2K/` te vaje,
   nato v mapi vaje 2, zato je ni treba prenesti dvakrat. Drugo mesto lahko podaš s spremenljivko okolja `DIV2K_DIR`.
3. Iz te mape zaženi:

```bash
python train.py              # 1000 epoh, približno 1 ura in pol na RTX 5070 Laptop
python -m pytest tests       # testi
```

Po prekinitvi se učenje nadaljuje iz `models/checkpoint.pt`. Če te datoteke ni, `train.py` začne znova in prepiše priložene modele.
Če je učenje že končano, ukaz ne naredi ničesar. Za novo učenje ob ohranjenih modelih uporabi `python train.py --out models/ponovno`.
Poročilo uporablja shranjene modele, zato učenje za ogled ni potrebno.
