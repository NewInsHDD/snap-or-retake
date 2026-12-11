"""Convert the official ConvNeXt-T ImageNet-22k->1k checkpoint (facebookresearch/ConvNeXt, MIT licence,
https://dl.fbaipublicfiles.com/convnext/convnext_tiny_22k_1k_224.pth) to torchvision key names.
Check: strict load into torchvision convnext_tiny (every key and shape must match; swapped layers would fail on shape).
Manual check (2026-12-09): on 4 training photos at 224 px both the converted and the torchvision IMAGENET1K weights
predict document classes (envelope / menu / crossword puzzle / book jacket / packet). The noise check below is not informative."""
import sys, torch, torchvision
from pathlib import Path
CK = Path('/home/ec2-user/SageMaker/snap-or-retake/cache/torch/hub/checkpoints')
NAME = sys.argv[1] if len(sys.argv) > 1 else 'convnext_tiny_22k_1k_224'   # e.g. convnext_small_22k_1k_224
ARCH = NAME.split('_22k')[0]
src = torch.load(CK / f'{NAME}.pth', map_location='cpu', weights_only=False)['model']
out = {}
for k, v in src.items():
    p = k.split('.')
    if p[0] == 'downsample_layers':
        i, j = int(p[1]), int(p[2])
        out[f'features.{2 * i}.{j}.' + '.'.join(p[3:])] = v
    elif p[0] == 'stages':
        i, j, name = int(p[1]), int(p[2]), p[3]
        base = f'features.{2 * i + 1}.{j}.'
        if name == 'gamma': out[base + 'layer_scale'] = v[:, None, None]
        else: out[base + 'block.' + {'dwconv': '0', 'norm': '2', 'pwconv1': '3', 'pwconv2': '5'}[name] + '.' + p[4]] = v
    elif p[0] == 'norm': out['classifier.0.' + p[1]] = v
    elif p[0] == 'head': out['classifier.2.' + p[1]] = v
    else: raise KeyError(k)
m = getattr(torchvision.models, ARCH)(weights=None)
m.load_state_dict(out, strict=True)
print('strict load ok', ARCH)
if ARCH != 'convnext_tiny':
    torch.save(out, CK / f'{NAME}_tv.pth'); print('saved', len(out), 'tensors'); sys.exit(0)
# sanity: official torchvision IMAGENET1K weights and the converted 22k->1k weights should agree on the top-1 class
# of a synthetic smooth image far more often than chance (same label space, both ~82% ImageNet top-1).
ref = torchvision.models.convnext_tiny(weights=None)
ref.load_state_dict(torch.load(CK / 'convnext_tiny-983f1562.pth', map_location='cpu', weights_only=True))
m.eval(); ref.eval()
from PIL import Image
import numpy as np
torch.manual_seed(0)
x = torch.nn.functional.interpolate(torch.randn(16, 3, 14, 14), size=224, mode='bicubic')
with torch.no_grad():
    a, b = m(x).softmax(1), ref(x).softmax(1)
print('top1 agreement on smooth noise', float((a.argmax(1) == b.argmax(1)).float().mean()),
      'corr of mean probs', float(np.corrcoef(a.mean(0), b.mean(0))[0, 1]))
torch.save(out, CK / f'{NAME}_tv.pth'); print('saved', len(out), 'tensors')
