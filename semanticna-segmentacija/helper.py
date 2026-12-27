"""Metrike za semantično segmentacijo z dvema razredoma (besedilo / ozadje).

    IoU  = |A presek B| / |A unija B|
    Dice = 2 |A presek B| / (|A| + |B|)

A je napovedana maska, B prava maska. Obe metriki upoštevata samo piksle besedila,
zato ju (za razliko od natančnosti) velika površina ozadja ne izboljša.
"""
import torch


def _to_bool(mask):
    """Tenzor ali tabela z vrednostmi 0/1 -> tenzor tipa bool."""
    return torch.as_tensor(mask) > 0.5


def calculate_iou(output, target):
    """IoU ene slike. Če sta obe maski prazni, je napoved popolna in vrnemo 1."""
    a, b = _to_bool(output), _to_bool(target)
    union = (a | b).sum().item()
    return (a & b).sum().item() / union if union > 0 else 1.0


def calculate_dice_coeff(output, target):
    """Dice koeficient ene slike. Če sta obe maski prazni, vrnemo 1."""
    a, b = _to_bool(output), _to_bool(target)
    total = a.sum().item() + b.sum().item()
    return 2 * (a & b).sum().item() / total if total > 0 else 1.0


def calculate_pixel_accuracy(output, target):
    """Delež pravilno razvrščenih pikslov (besedilo in ozadje skupaj)."""
    return (_to_bool(output) == _to_bool(target)).float().mean().item()


@torch.no_grad()
def evaluate(model, loader, device):
    """Vrne seznama IoU in Dice, po eno vrednost za VSAKO sliko.

    Slike gredo skozi mrežo v paketih (hitreje), metrike pa računamo za vsako sliko
    posebej, sicer standardni odklon po slikah ne bi imel pomena.
    """
    model.eval()
    iou_list, dice_list = [], []
    for inputs, targets in loader:
        outputs = torch.sigmoid(model(inputs.to(device))) > 0.5
        targets = targets.to(device)
        for output, target in zip(outputs, targets):
            iou_list.append(calculate_iou(output, target))
            dice_list.append(calculate_dice_coeff(output, target))
    return iou_list, dice_list
