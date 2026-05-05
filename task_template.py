import os
import sys
import torch

import requests
import argparse
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

# ── Install missing packages ──────────────────────────────────────────────────
user_site = site.getusersitepackages()
if user_site not in sys.path:
    sys.path.insert(0, user_site)

def install_if_missing(package):
    try:
        __import__(package)
    except ImportError:
        pkg = 'scikit-learn' if package == 'sklearn' else package
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "--user"])
        if user_site not in sys.path:
            sys.path.insert(0, user_site)

install_if_missing('sklearn')
install_if_missing('pandas')
install_if_missing('torch')

import pandas as pd
from pathlib import Path
from scipy.stats import norm
from sklearn.metrics import roc_curve
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.models import resnet18
import torchvision.transforms as transforms

# ── config ────────────────────────────────────────────────────────────────────
BASE       = Path(__file__).parent
PUB_PATH   = BASE / "pub.pt"
PRIV_PATH  = BASE / "priv.pt"
MODEL_PATH = BASE / "model.pt"
OUTPUT_CSV = BASE / "submission.csv"

BASE_URL = "http://34.63.153.158"  # DO NOT CHANGE
API_KEY  = "YOUR_API_KEY_HERE"
TASK_ID  = "01-mia"               # DO NOT CHANGE

NUM_REFS        = 4
TRAIN_EPOCHS    = 30
POPULATION_FRAC = 0.25
BATCH           = 64
LR              = 1e-5

# ── dataset classes (keep original names for torch.load compatibility) ────────
class TaskDataset(Dataset):
    def __init__(self, transform=None):
        self.ids       = []
        self.imgs      = []
        self.labels    = []
        self.transform = transform

    def __getitem__(self, index):
        id_   = self.ids[index]
        img   = self.imgs[index]
        if self.transform is not None:
            img = self.transform(img)
        label = self.labels[index]
        return id_, img, label

    def __len__(self):
        return len(self.ids)


class MembershipDataset(TaskDataset):
    def __init__(self, transform=None):
        super().__init__(transform)
        self.membership = []

    def __getitem__(self, index):
        id_, img, label = super().__getitem__(index)
        return id_, img, label, self.membership[index]


# ── load datasets ─────────────────────────────────────────────────────────────
print("Loading datasets...")
pub_ds  = torch.load(PUB_PATH,  weights_only=False)
priv_ds = torch.load(PRIV_PATH, weights_only=False)

priv_ds.__class__ = TaskDataset

MEAN = [0.7406, 0.5331, 0.7059]
STD  = [0.1491, 0.1864, 0.1301]
transform = transforms.Compose([
    transforms.Resize(32),
    transforms.Normalize(mean=MEAN, std=STD),
])
pub_ds.transform  = transform
priv_ds.transform = transform

gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {gpu}")

# ── model factory ─────────────────────────────────────────────────────────────
def make_classifier():
    net         = resnet18(weights=None)
    net.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    net.fc      = nn.Linear(512, 9)
    return net.to(gpu)

# ── scaled margin ─────────────────────────────────────────────────────────────
def scaled_margin(raw_logits, targets):
    z       = raw_logits / 2.0
    correct = z.gather(1, targets.view(-1, 1)).squeeze(1)
    mask    = torch.ones_like(z, dtype=torch.bool)
    mask.scatter_(1, targets.view(-1, 1), False)
    others  = z[mask].view(z.size(0), -1)
    return correct - torch.logsumexp(others, dim=1)

# ── collect margins from a loader ─────────────────────────────────────────────
def collect_margins(net, loader):
    net.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            imgs   = batch[1].to(gpu)
            labels = batch[2].to(gpu)
            out.append(scaled_margin(net(imgs), labels).cpu())
    return torch.cat(out).numpy()

# ── Step 1: split pub non-members into reference-train and population-Z ───────
print("Splitting pub non-members into reference-train and population-Z sets...")

membership_flags = np.array([pub_ds.membership[i] for i in range(len(pub_ds))])
nonmem_positions = np.where(membership_flags == 0)[0]

rng              = np.random.default_rng(seed=7)
nonmem_positions = nonmem_positions[rng.permutation(len(nonmem_positions))]

n_pop           = len(nonmem_positions) // int(1 / POPULATION_FRAC)
pop_positions   = nonmem_positions[-n_pop:]
train_positions = nonmem_positions[:-n_pop]

print(f"  Reference training set : {len(train_positions)} samples")
print(f"  Population Z set       : {len(pop_positions)} samples")

# ── Step 2: train reference models ───────────────────────────────────────────
margins_on_priv = np.zeros((NUM_REFS, len(priv_ds)))
margins_on_pop  = np.zeros((NUM_REFS, len(pop_positions)))
margins_on_pub  = np.zeros((NUM_REFS, len(pub_ds)))

ref_train_loader = DataLoader(
    Subset(pub_ds, train_positions),
    batch_size=BATCH, shuffle=True
)

for r in range(NUM_REFS):
    print(f"Training reference model {r+1}/{NUM_REFS}...")

    ref_net = make_classifier()
    optim   = torch.optim.Adam(ref_net.parameters(), lr=LR)

    ref_net.train()
    for ep in range(TRAIN_EPOCHS):
        for batch in ref_train_loader:
            imgs, labels = batch[1].to(gpu), batch[2].to(gpu)
            optim.zero_grad()
            F.cross_entropy(ref_net(imgs), labels).backward()
            optim.step()
        if (ep + 1) % 10 == 0:
            print(f"  epoch {ep+1}/{TRAIN_EPOCHS}")

    margins_on_priv[r] = collect_margins(ref_net,
        DataLoader(priv_ds, batch_size=BATCH, shuffle=False))

    margins_on_pop[r] = collect_margins(ref_net,
        DataLoader(Subset(pub_ds, pop_positions), batch_size=BATCH, shuffle=False))

    margins_on_pub[r] = collect_margins(ref_net,
        DataLoader(pub_ds, batch_size=BATCH, shuffle=False))

    del ref_net
    torch.cuda.empty_cache()

ref_priv_avg = margins_on_priv.mean(axis=0)
ref_pop_avg  = margins_on_pop.mean(axis=0)
ref_pub_avg  = margins_on_pub.mean(axis=0)

# ── Step 3: evaluate target model ────────────────────────────────────────────
print("Loading target model...")
target = make_classifier()
target.load_state_dict(torch.load(MODEL_PATH, map_location=gpu))
target.eval()

priv_ids_list       = []
target_priv_margins = []
with torch.no_grad():
    for batch in DataLoader(priv_ds, batch_size=BATCH, shuffle=False):
        imgs, labels = batch[1].to(gpu), batch[2].to(gpu)
        target_priv_margins.append(scaled_margin(target(imgs), labels).cpu())
        priv_ids_list.extend(batch[0].tolist())
target_priv_margins = torch.cat(target_priv_margins).numpy()

target_pop_margins = collect_margins(target,
    DataLoader(Subset(pub_ds, pop_positions), batch_size=BATCH, shuffle=False))

pub_true_membership = []
target_pub_margins  = []
with torch.no_grad():
    for batch in DataLoader(pub_ds, batch_size=BATCH, shuffle=False):
        imgs, labels = batch[1].to(gpu), batch[2].to(gpu)
        target_pub_margins.append(scaled_margin(target(imgs), labels).cpu())
        pub_true_membership.extend(batch[3].tolist())
target_pub_margins  = torch.cat(target_pub_margins).numpy()
pub_true_membership = np.array(pub_true_membership)

# ── Step 4: likelihood ratio scores ──────────────────────────────────────────
print("Computing final MIA scores...")

pop_llr  = target_pop_margins - ref_pop_avg
null_mu  = pop_llr.mean()
null_std = max(pop_llr.std(), 1e-6)

priv_llr               = target_priv_margins - ref_priv_avg
final_membership_scores = norm.cdf(priv_llr, loc=null_mu, scale=null_std)

# ── local evaluation ──────────────────────────────────────────────────────────
pub_llr         = target_pub_margins - ref_pub_avg
pub_rmia_scores = norm.cdf(pub_llr, loc=null_mu, scale=null_std)

fpr, tpr, _ = roc_curve(pub_true_membership, pub_rmia_scores)
best_idx    = np.argmin(np.abs(fpr - 0.05))
print(f"\nLocal TPR @ 5% FPR: {tpr[best_idx]:.4f}\n")

# ── save CSV ──────────────────────────────────────────────────────────────────
clean_ids = [str(i.item()) if torch.is_tensor(i) else str(i) for i in priv_ids_list]
df = pd.DataFrame({
    "id":    clean_ids,
    "score": final_membership_scores
})
df.to_csv(OUTPUT_CSV, index=False)
print(f"Saved submission.csv ({len(df)} rows)")


import sys
import requests
from pathlib import Path
import os
api_key = os.getenv("API_KEY")
print(api_key)
# ── config ────────────────────────────────────────────────────────────────────
BASE       = Path(__file__).parent
OUTPUT_CSV = BASE / "submission.csv"
BASE_URL   = "http://34.63.153.158"   # DO NOT CHANGE
API_KEY    = "2204ff1285794c2c680f6d968820b9ff"  
TASK_ID    = "01-mia"                 # DO NOT CHANGE

# ── submit ────────────────────────────────────────────────────────────────────
def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)

if not OUTPUT_CSV.exists():
    die(f"File not found: {OUTPUT_CSV}")

print(f"Submitting {OUTPUT_CSV} ...")

try:
    with open(OUTPUT_CSV, "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/submit/{TASK_ID}",
            headers={"X-API-Key": API_KEY},
            files={"file": (OUTPUT_CSV.name, f, "application/csv")},
            timeout=(10, 600),
        )
    try:
        body = resp.json()
    except Exception:
        body = {"raw_text": resp.text}

    if resp.status_code == 413:
        die("Upload rejected: file too large (HTTP 413).")

    resp.raise_for_status()

    print("Successfully submitted.")
    print("Server response:", body)
    submission_id = body.get("submission_id")
    if submission_id:
        print(f"Submission ID: {submission_id}")

except requests.exceptions.RequestException as e:
    detail = getattr(e, "response", None)
    print(f"Submission error: {e}")
    if detail is not None:
        try:
            print("Server response:", detail.json())
        except Exception:
            print("Server response (text):", detail.text)
    sys.exit(1)