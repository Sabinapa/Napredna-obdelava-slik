"""Sestavi porocilo.ipynb iz spodnjih celic. Zagon (iz mape naloge): python zagovor/make_porocilo.py

Zvezek nato izvedemo in izvozimo:
    python -m nbconvert --to notebook --execute --inplace porocilo.ipynb
    python -m nbconvert --to html porocilo.ipynb
"""
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
text = (Path(__file__).resolve().parent / 'porocilo_celice.md').read_text(encoding='utf-8')

# Celice s kodo so med ```python in ```, vse ostalo je besedilo. Vrstica "%%%%" loči dve besedilni celici.
cells = []
for part in re.split(r'(^```python\n.*?^```$)', text, flags=re.S | re.M):
    if part.startswith('```python\n'):
        cells.append(nbformat.v4.new_code_cell(part[len('```python\n'):-3].strip()))
    else:
        cells += [nbformat.v4.new_markdown_cell(m.strip()) for m in part.split('\n%%%%\n') if m.strip()]

for i, c in enumerate(cells):
    c['id'] = f'celica-{i:02d}'
nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
               'language_info': {'name': 'python'}}
nbformat.write(nb, str(ROOT / 'porocilo.ipynb'))
print(len(cells), 'celic')
