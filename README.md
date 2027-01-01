# Napredna uporaba slik

Laboratorijske vaje pri predmetu **Napredna uporaba slik** (FERI, magistrski študij).
Vsaka vaja je v svoji mapi z navodili, kodo v Pythonu in poročilom v obliki Jupyter zvezka.

**Avtorica:** Sabina Paurič

## Vaje

| # | Vaja | Opis | Mapa |
|---|---|---|---|
| 1 | Odstranjevanje šuma | Nevronska mreža za odstranjevanje Gaussovega in pegastega šuma, zgledovana po filtriranju z ohranjanjem robov | [`Odstranjevanje-suma/`](Odstranjevanje-suma/) |
| 2 | Semantična segmentacija | Mreža U-Net, ki na sliki označi piksle besedila, naučena na umetnih slikah iz fotografij DIV2K | [`semanticna-segmentacija/`](semanticna-segmentacija/) |
| 3 | Doslikava | Zmanjšan U-Net z delno konvolucijo, ki zapolni manjkajoče dele slike | [`Doslikava/`](Doslikava/) |

## Vaja 1 – Odstranjevanje šuma

Mreža **EPSFilterNet** ima dve veji:
- **veja filtrov**: vsak barvni kanal (R, G, B) filtrira z 8 naučljivimi linearnimi filtri 11 × 11,
- **veja uteži**: 3 ResNet bloki (32 kanalov) in softmax za vsak piksel izbereta, kateri filtri se uporabijo.

Izhod je utežena vsota filtriranih slik. Mreža se tako sama nauči glajenja, ki ohranja robove.

Učni podatki so umetne slike 256 × 256 z naključnimi trikotniki, štirikotniki, elipsami in zvezdami, ki jim dodamo aditivni Gaussov šum ali multiplikativni pegast šum (σ ∈ [0.1, 0.3]).

**Rezultati** (1000 testnih slik, povprečni PSNR):

| šum | zašumljena | mediana 5×5 | bilateralni | **mreža** |
|---|---|---|---|---|
| aditivni | 15.5 dB | 24.5 dB | 20.7 dB | **30.1 dB** |
| multiplikativni | 20.3 dB | 27.7 dB | 28.2 dB | **34.8 dB** |

Struktura mape je opisana v [`Odstranjevanje-suma/README.md`](Odstranjevanje-suma/README.md).

## Vaja 2 – Semantična segmentacija

Zmanjšana mreža **U-Net** (32–64–128 filtrov, dno 256, 1,93 milijona parametrov) za vsak piksel pove, ali pripada besedilu.
Učne slike nastanejo sproti: na izrez fotografije DIV2K se izpiše naključno besedilo s teksturo druge fotografije, sledijo
rotacija, skaliranje, preslikave in učinki kamere (svetlost, neostrina, šum, JPEG). Učenje traja 1000 epoh po 1024 novih slik.

**Rezultati** (1000 umetnih testnih slik, povprečje ± standardni odklon):

| metrika | rezultat |
|---|---|
| IoU | **0,777 ± 0,241** |
| Dice | **0,846 ± 0,211** |

Na pravih fotografijah mreža najde večino velikih napisov, drobno besedilo pa pogosto spregleda.
Priprava zbirke DIV2K in struktura mape sta opisani v [`semanticna-segmentacija/README.md`](semanticna-segmentacija/README.md).

## Vaja 3 – Doslikava

Zmanjšana mreža **U-Net z delno konvolucijo** (427.875 parametrov) zapolni luknje v obliki debelih črt. Delna konvolucija
uporabi samo znane piksle, rezultat pa popravi glede na njihovo število. Učenje traja 1000 epoh po 1024 novih slik.

**Rezultati** (1000 umetnih testnih slik, samo v luknjah, povprečje ± standardni odklon):

| metoda | L1 | PSNR [dB] | SSIM |
|---|---|---|---|
| OpenCV (Telea) | 0,0497 ± 0,0352 | 25,06 ± 7,92 | 0,664 ± 0,188 |
| **mreža** | **0,0444 ± 0,0316** | **25,69 ± 7,11** | **0,691 ± 0,175** |

Gladke površine in večje robove zapolni dobro, drobno teksturo zgladi. Struktura mape je opisana v [`Doslikava/README.md`](Doslikava/README.md).

## Zagon

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install opencv-python numpy matplotlib scikit-image torchinfo jupyter pytest
```

Nato odprite `porocilo.ipynb` v mapi posamezne vaje. Naučeni modeli so v podmapi `models/`.

- **Vaja 1**, ponovno učenje: `cd Odstranjevanje-suma` in `python train.py final`.
- **Vaja 2** potrebuje tudi zbirko DIV2K (približno 4 GB), ponovno učenje: `cd semanticna-segmentacija` in `python train.py`.
- **Vaja 3** uporablja isto zbirko DIV2K kot vaja 2, ponovno učenje: `cd Doslikava` in `python train.py`.
