# Vaja 2 – Semantična segmentacija besedila

Mreža U-Net za vsak piksel barvne slike določi, ali pripada besedilu ali ozadju. Uči se samo na umetnih slikah:
na izreze fotografij DIV2K izpišemo naključno besedilo, zato pravilno masko vedno poznamo.

## Rezultati

1000 umetnih testnih slik iz fotografij, ki jih mreža pri učenju ni videla (povprečje ± standardni odklon):

| Model | IoU | Dice |
|---|---|---|
| po 100 epohah | 0,472 ± 0,299 | 0,580 ± 0,306 |
| po 300 epohah | 0,690 ± 0,254 | 0,783 ± 0,225 |
| po 500 epohah | 0,741 ± 0,250 | 0,821 ± 0,219 |
| po 1000 epohah | 0,781 ± 0,225 | 0,853 ± 0,191 |
| **končni model** (epoha 988, najnižja validacijska napaka) | **0,777 ± 0,241** | **0,846 ± 0,211** |

Na pravih fotografijah mreža najde večino velikih, kontrastnih napisov. Drobno besedilo pogosto spregleda,
nekatere oblike, podobne črkam, pa označi po pomoti.

Pri učenju so pomembni **učinki kamere** (svetlost, neostrina, šum, JPEG). Brez njih je bil IoU na čistih umetnih slikah
0,930, na slikah z učinki pa le 0,220, na fotografijah pa mreža besedila skoraj ni našla.

## Kje je kaj

| Pot | Vsebina |
|---|---|
| `mapa navodila/` | navodila profesorja |
| `zapiski/report.ipynb` | primer poročila (izhodišče, ni na GitHubu) |
| `porocilo.ipynb`, `porocilo.html` | **poročilo** (zvezek in izvoz HTML) |
| `dataset.py` | fotografije, izpis besedila, augmentacija, učinki kamere |
| `neural_network.py` | mreža U-Net, učenje, uporaba na poljubni sliki |
| `helper.py` | metriki IoU in Dice, ovrednotenje |
| `train.py` | celotno učenje |
| `slike/` | fotografije za preizkus |
| `models/` | naučeni modeli in zgodovina učenja, `brez_ucinkov/` je prvo učenje za primerjavo |
| `logs/` | izpisi učenja |
| `tests/` | avtomatski testi |
| `zagovor/` | gradivo za zagovor (Word) in skripte, ki ga ustvarijo |
| `oddaja/naloga.zip` | datoteka za oddajo (ni na GitHubu) |

## Zagon

1. Pripravi okolje po navodilih v [glavnem README](../README.md).
2. S strani [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) prenesi *Train Data (HR images)* in *Validation Data (HR images)*, skupaj približno 4 GB.
3. Slike razpakiraj tako, da so datoteke PNG neposredno v mapah `datasets/DIV2K/train/` (800 slik) in `datasets/DIV2K/val/` (100 slik).
4. Iz te mape zaženi:

```bash
python train.py              # 1000 epoh, približno 1 ura in 36 minut na RTX 5070 Laptop
python -m pytest tests       # testi
```

Po prekinitvi se učenje nadaljuje iz `models/checkpoint.pt`. Če te datoteke ni, `train.py` začne znova in prepiše priložene modele.
Poročilo uporablja shranjene modele, zato učenje za ogled ni potrebno. Prvi zagon pripravi hitrejši predpomnilnik slik v `datasets/cache/`.
