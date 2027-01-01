"""Recepti za predstavitev v živo. Iste nize uporabita Zagovor_koda.docx in preizkus receptov
(python zagovor/recepti.py), zato je v dokumentu natanko koda, ki je bila res zagnana."""

RECEPTI = {
'nova_slika': '''show_results([123])  # zamenjaj 123 s številom od 0 do 999
print('L1, PSNR, SSIM:', final[123].round(3))''',

'svoja_maska': '''image = test_dataset[123][0]  # testna slika
mask = np.ones((256, 256), np.uint8)  # vse znano
cv2.line(mask, (40, 200), (220, 60), 0, 10)  # črta: začetek, konec, vrednost 0, debelina 10
cv2.putText(mask, 'FERI', (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 2, 0, 8)
photo = (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
out, final_img = inpaint(model, photo, mask)
_, axes = plt.subplots(1, 3, figsize=(12, 4))
show_row(axes, [ds.apply_mask(photo, mask) / 255, out, final_img], ['maskirana', 'izhod NM', 'končna slika'])
plt.show()''',

'debelina': '''image = test_dataset[123][0]
photo = (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
_, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, w in zip(axes, (8, 16, 28, 50)):
    mask = np.ones((256, 256), np.uint8); mask[:, 110:110 + w] = 0  # navpičen pas širine w
    show_row([ax], [inpaint(model, photo, mask)[1]], [f'širina luknje {w}'])
plt.show()''',

'epohe': '''image, masked, mask = test_dataset[123]
_, axes = plt.subplots(1, 5, figsize=(18, 4))
for ax, e in zip(axes, (50, 100, 300, 500, 1000)):
    out = run(load_model(f'models/model_{e}.pt', device), masked, mask)
    show_row([ax], [composite(image, out, mask)], [f'{e} epoh, PSNR {net.hole_psnr(out[None], image[None], mask[None]):.1f} dB'])
plt.show()''',

'fotografija': '''photo, mask, masked, out, final_img = photo_example('slike/knjigi_umorke.png', seed=7)  # zamenjaj ime ali seme
_, axes = plt.subplots(1, 3, figsize=(18, 5))
show_row(axes, [masked, out, final_img], ['maskirana', 'izhod NM', 'končna slika'])
plt.show()''',

'opencv': '''image, masked, mask = test_dataset[123]
telea_img = helper.opencv_method(masked[None], mask[None])[0]
_, axes = plt.subplots(1, 3, figsize=(12, 4))
show_row(axes, [image, telea_img, composite(image, run(model, masked, mask), mask)], ['izvorna', 'OpenCV', 'mreža'])
plt.show()
print('PSNR: OpenCV', telea[123, 1].round(2), ' mreža', final[123, 1].round(2))''',

'ucenje': '''small = data_generator(sets['učna'], 256, 256, seed=5)  # 256 novih učnih slik
small_loader = DataLoader(small, batch_size=16)
torch.manual_seed(0)
m = PartialUNet().to(device)  # nova, nenaučena mreža
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
h = nn_train(m, small_loader, 5, opt, {})''',

'rocno': '''x = torch.tensor([[.6, .6, 0], [.6, .6, 0], [.6, 0, 0]])[None, None]  # okence 3 x 3
mask = (x > 0).float()  # 5 veljavnih pikslov
pc = PartialConv2d(1, 1)
torch.nn.init.constant_(pc.conv.weight, 1 / 9); torch.nn.init.zeros_(pc.conv.bias)
with torch.no_grad():
    print('navadna:', round(pc.conv(x * mask)[0, 0, 1, 1].item(), 3))
    print('delna:  ', round(pc(x, mask)[0][0, 0, 1, 1].item(), 3))''',
}

if __name__ == '__main__':
    # Recepte dodamo na konec poročila in ves zvezek zaženemo v začasni datoteki.
    import tempfile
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
