# Vaja 1 – Odstranjevanje šuma

Kje je kaj:

| Pot | Vsebina |
|---|---|
| `navodila` | navodila profesorja |
| `zapiski/report.ipynb` | primer poročila (izhodišče) |
| `porocilo.ipynb`, `porocilo.html` | **poročilo** (zvezek in HTML izvoz) |
| `generate_image.py` | generiranje učnih slik z liki |
| `generate_noise.py` | aditivni in multiplikativni šum |
| `neural_network.py` | mreža EPSFilterNet, učenje, evalvacija, SNR/PSNR |
| `train.py` | skripta za učenje (`python train.py experiments` / `python train.py final`) |
| `slike/` | resnične fotografije za kvalitativno oceno (proste testne slike iz scikit-image: mačka, astronavtka, kava) |
| `models/` | naučena modela (`.pt`) in rezultati poskusov (`experiments.json`) |
| `logs/` | izpisi učenja |
| `tests/` | avtomatski testi (`python -m pytest tests`) |
| `oddaja/naloga.zip` | **datoteka za oddajo** (porocilo.ipynb, porocilo.html, .py datoteke) |
| `zagovor/` | Word poročilo za pripravo na zagovor |

Okolje: `.venv` v korenu projekta (Python 3.14, PyTorch s CUDA).
