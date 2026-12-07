"""
make_notebook.py — Builds notebooks/fsl_cnn_walkthrough.ipynb from the code below.

The notebook is executed once (with outputs saved) so the Jupyter Book can show
real outputs without re-running anything on GitHub. Re-create it with:
    python src/make_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/fsl_cnn_walkthrough.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "fsl_cnn_walkthrough.ipynb"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("""# Code walkthrough

This notebook runs the main pieces of the project end to end: loading the data, building the CNN, a short demonstration of training, and the final evaluation of the trained model on the test set. The full scripts are in the `src/` folder of the repository:

| Script | What it does |
|---|---|
| `download_data.py` | Downloads the dataset |
| `data.py` | Loading, label mapping, train/validation/test split, augmentation |
| `eda.py`, `duplicates.py` | Phase 2 figures and the near-duplicate analysis |
| `model.py` | The `SignCNN` architecture |
| `train.py` | Training loop with early stopping and learning-rate scheduling |
| `experiments.py` | Ablation study and learning-rate study |
| `evaluate.py` | Test metrics, confusion matrix, robustness tests, saliency maps |

The notebook was executed once after training, and the outputs below are from that run."""),
    code("""import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path('..') / 'src'))

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import data as D
import plotstyle as S
from model import SignCNN, count_params
S.apply()   # shared seaborn theme used by every figure in the project
print('PyTorch', torch.__version__, '| seaborn', sns.__version__)"""),
    md("## 1. Load the data"),
    code("""Xtr, ytr, Xva, yva, Xte, yte = D.load_splits()
print('train', Xtr.shape, ' validation', Xva.shape, ' test', Xte.shape)
print('letters:', ''.join(D.LETTERS))

fig, axes = plt.subplots(1, 8, figsize=(12, 2))
for ax, ch in zip(axes, 'ABCELOVY'):
    c = D.LETTERS.index(ch)
    ax.imshow(Xtr[np.where(ytr == c)[0][0]], cmap='gray'); S.image_axes(ax, ch)
plt.show()"""),
    md("## 2. Build the model"),
    code("""model = SignCNN(num_classes=D.NUM_CLASSES)
print(model)
print(f'\\ntrainable parameters: {count_params(model):,}')"""),
    md("""## 3. Training, briefly

The real training run (`python src/train.py --epochs 30`) takes about 20 minutes on a laptop CPU. To show the loop working, here is a single epoch with data augmentation on. Even one pass over the data gets validation accuracy above 90%, mostly because of the near-duplicates discussed in Phase 2."""),
    code("""from train import Config, run_training
t0 = time.time()
demo_model, demo_hist, demo_res = run_training(Config(epochs=1, tag='demo'))
print(f'one epoch took {time.time() - t0:.0f} s')"""),
    md("## 4. Load the trained model and evaluate on the test set"),
    code("""res = json.loads(Path('../results/train_result_final.json').read_text())
cfg = res['cfg']
final = SignCNN(num_classes=D.NUM_CLASSES, dropout=cfg['dropout'], use_bn=cfg['use_bn'], width=cfg['width'])
final.load_state_dict(torch.load('../models/final_cnn.pt', map_location='cpu'))
final.eval()
print('trained for', res['epochs_run'], 'epochs; best validation accuracy',
      round(res['best_val_acc'], 4), 'at epoch', res['best_epoch'])

with torch.no_grad():
    probs = torch.softmax(final(torch.from_numpy(Xte).unsqueeze(1).float()), 1).numpy()
pred = probs.argmax(1)
print(f'test accuracy: {(pred == yte).mean():.4f}  ({(pred != yte).sum()} errors out of {len(yte)})')
print(classification_report(yte, pred, target_names=D.LETTERS, digits=3))"""),
    code("""cm = confusion_matrix(yte, pred)
pct = 100 * cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(8, 7))
sns.heatmap(pct, cmap='Blues', vmin=0, vmax=100, square=True, linewidths=0.3, linecolor='white',
            xticklabels=D.LETTERS, yticklabels=D.LETTERS,
            cbar_kws={'label': '% of true letter', 'shrink': 0.8}, ax=ax)
ax.set(xlabel='Predicted letter', ylabel='True letter', title='Normalized confusion matrix (test)')
ax.tick_params(axis='y', rotation=0)
plt.show()"""),
    md("## 5. Predictions on individual test images"),
    code("""rng = np.random.default_rng(7)
idx = rng.choice(len(Xte), 6, replace=False)
fig, axes = plt.subplots(2, 6, figsize=(14, 4.5), gridspec_kw={'height_ratios': [1.3, 1]})
for col, k in enumerate(idx):
    axes[0, col].imshow(Xte[k], cmap='gray')
    ok = pred[k] == yte[k]
    S.image_axes(axes[0, col], f'true {D.LETTERS[yte[k]]}, pred {D.LETTERS[pred[k]]}',
                 color=S.GREEN if ok else S.RED)
    top = np.argsort(probs[k])[-3:][::-1]
    df = pd.DataFrame({'letter': [D.LETTERS[t] for t in top], 'p': probs[k][top]})
    sns.barplot(data=df, x='p', y='letter', color=S.BLUE, ax=axes[1, col])
    axes[1, col].set(xlim=(0, 1), xlabel='probability', ylabel='')
plt.tight_layout(); plt.show()"""),
    md("""The full set of figures (training curves, ablation study, robustness tests, saliency maps) is produced by `src/evaluate.py` and discussed in the Phase 4 report."""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
OUT.parent.mkdir(exist_ok=True)
nbf.write(nb, OUT)
print("wrote", OUT)
