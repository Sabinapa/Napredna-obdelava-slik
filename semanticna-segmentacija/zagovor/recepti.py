"""Recepti za predstavitev v živo. Iste nize uporabita Zagovor_koda.docx in preizkus receptov
(python zagovor/recepti.py), zato je v dokumentu natanko koda, ki je bila res zagnana."""

RECEPTI = {
'nova_slika': '''x, y = test_dataset[123]                          # zamenjaj 123 s številom od 0 do 999
with torch.no_grad():
    out = torch.sigmoid(model(x[None].to(device)))[0].cpu() > 0.5
_, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, s, t in zip(ax, [x.permute(1, 2, 0), y[0], out[0]], ['vhod', 'prava maska', 'mreža']):
    a.imshow(s, cmap='gray'); a.set_title(t); a.axis('off')
plt.show()
print('IoU:', round(calculate_iou(out, y), 3), ' Dice:', round(calculate_dice_coeff(out, y), 3))''',

'besedilo': '''img = np.load(sets['testna'][5], mmap_mode='r')[200:456, 300:556].copy()    # ozadje 256 x 256
cv2.putText(img, 'FERI 2026', (10, 140), cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
prob = predict(model, img)
_, ax = plt.subplots(1, 2, figsize=(9, 4.5))
ax[0].imshow(img); ax[1].imshow(prob > 0.5, cmap='gray')
for a in ax: a.axis('off')
plt.show()''',

'fotografija': '''show_photo('slike/knjigi_umorke.png', title='moja slika')       # zamenjaj ime datoteke''',

'velikost': '''for m in (400, 800, 1600):
    show_photo('slike/trgovina_mercator.png', max_side=m, title=f'daljša stranica {m}')''',

'prag': '''x, y = test_dataset[123]
prob = predict(model, (x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
for prag in (0.1, 0.3, 0.5, 0.7, 0.9):
    print('prag', prag, ' IoU', round(calculate_iou(prob > prag, y[0]), 3))''',

'epohe': '''show_results([123, 200], names=('100', '300', '500', '1000'))''',

'ucenje': '''small = data_generator(sets['učna'], 256, 256, seed=5)              # 256 novih učnih slik
small_loader = DataLoader(small, batch_size=16)
m = UNet(3, 1, 32).to(device)                                       # nova, nenaučena mreža
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
h = nn_train(m, small_loader, small_loader, 5, opt, nn.BCEWithLogitsLoss(), {})''',

'metriki': '''a = np.array([[1, 1, 0], [0, 1, 0]])                                 # napoved mreže
b = np.array([[1, 0, 0], [0, 1, 1]])                                 # prava maska
print('IoU ', calculate_iou(a, b), ' (skupna 2, unija 4)')
print('Dice', calculate_dice_coeff(a, b), ' (2*2 / (3 + 3))')''',
}

if __name__ == '__main__':
    # Recepte dodamo na konec poročila in ves zvezek zaženemo v začasni datoteki.
    import tempfile
    import time
    from pathlib import Path

    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor

    root = Path(__file__).resolve().parent.parent
    nb = nbformat.read(str(root / 'porocilo.ipynb'), 4)
    first = len(nb.cells)
    for name, code in RECEPTI.items():
        nb.cells.append(nbformat.v4.new_code_cell(f'import time; _t = time.time()\n{code}\nprint("RECEPT {name}", round(time.time() - _t, 1), "s")'))
    ExecutePreprocessor(timeout=900, kernel_name='python3').preprocess(nb, {'metadata': {'path': str(root)}})
    for c in nb.cells[first:]:
        print(''.join(o.get('text', '') for o in c.outputs))
    out = Path(tempfile.gettempdir()) / 'recepti_izvedeno.ipynb'
    nbformat.write(nb, str(out))
    print(out)
