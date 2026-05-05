import os
import sys
import torch
import pandas as pd
import numpy as np
import site
import subprocess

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

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18
import torchvision.transforms as transforms
import torch.nn.functional as F

# ── Config ────────────────────────────────────────────────────────────────────
BASE       = Path(__file__).parent
PUB_PATH   = BASE / "pub.pt"
PRIV_PATH  = BASE / "priv.pt"
MODEL_PATH = BASE / "model.pt"
OUTPUT_CSV = BASE / "submission.csv"
BATCH_SIZE = 128

# ── Dataset Classes ───────────────────────────────────────────────────────────
class TaskDataset(Dataset):
    def __init__(self, transform=None):
        self.ids = []; self.imgs = []; self.labels = []
        self.transform = transform
    def __getitem__(self, index):
        id_ = self.ids[index]
        img = self.imgs[index]
        if self.transform is not None: img = self.transform(img)
        return id_, img, self.labels[index]
    def __len__(self): return len(self.ids)

class MembershipDataset(TaskDataset):
    def __init__(self, transform=None):
        super().__init__(transform)
        self.membership = []
    def __getitem__(self, index):
        id_, img, label = super().__getitem__(index)
        return id_, img, label, self.membership[index]

def collate_drop_membership(batch):
    ids    = torch.stack([torch.tensor(b[0]) if not isinstance(b[0], torch.Tensor) else b[0] for b in batch])
    imgs   = torch.stack([b[1] for b in batch])
    labels = torch.stack([torch.tensor(b[2]) if not isinstance(b[2], torch.Tensor) else b[2] for b in batch])
    return ids, imgs, labels, torch.zeros(len(batch))

# ── Setup ─────────────────────────────────────────────────────────────────────
MEAN, STD = [0.7406, 0.5331, 0.7059], [0.1491, 0.1864, 0.1301]
transform = transforms.Compose([
    transforms.Resize(32),
    transforms.Normalize(mean=MEAN, std=STD),
])

print("Loading datasets...")
pub_ds  = torch.load(PUB_PATH,  weights_only=False)
priv_ds = torch.load(PRIV_PATH, weights_only=False)
pub_ds.transform  = transform
priv_ds.transform = transform

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── Build & Load Target Model ─────────────────────────────────────────────────
print("Loading target model...")
target_model = resnet18(weights=None)
target_model.conv1   = torch.nn.Conv2d(3, 64, 3, 1, 1, bias=False)
target_model.maxpool = torch.nn.Identity()
target_model.fc      = torch.nn.Linear(512, 9)
target_model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
target_model.eval().to(device)

# Hook to extract 512-D features
activations = {}
def hook_fn(m, i, o):
    activations['features'] = o.squeeze()
target_model.avgpool.register_forward_hook(hook_fn)

# ── Feature Extraction Engine ─────────────────────────────────────────────────
def extract_ml_features(loader, is_public=True):
    all_features = []
    all_memberships = []
    all_ids = []
    
    criterion = torch.nn.CrossEntropyLoss(reduction="none")
    
    with torch.no_grad():
        for batch in loader:
            ids, imgs, labels, mems = batch
            imgs, labels = imgs.to(device), labels.to(device)
            
            logits = target_model(imgs)
            probs = F.softmax(logits, dim=1)
            
            # Feature 1: Raw Loss
            loss = criterion(logits, labels).cpu().numpy()
            
            # Feature 2: Entropy
            entropy = -(probs * torch.log(probs + 1e-9)).sum(dim=1).cpu().numpy()
            
            # Feature 3: Max Probability (Confidence)
            max_prob = probs.max(dim=1).values.cpu().numpy()
            
            # Feature 4: Top-2 Margin (Gap between best and second best guess)
            sorted_probs, _ = torch.sort(probs, descending=True)
            margin = (sorted_probs[:, 0] - sorted_probs[:, 1]).cpu().numpy()
            
            # Feature 5: L2 Norm of internal 512-D features
            feats = activations['features']
            feature_norm = feats.norm(p=2, dim=1).cpu().numpy()
            
            # Feature 6: Correctness (Did it guess right?)
            is_correct = (logits.argmax(dim=1) == labels).float().cpu().numpy()

            # Stack into a matrix
            batch_features = np.column_stack((loss, entropy, max_prob, margin, feature_norm, is_correct))
            
            all_features.append(batch_features)
            all_memberships.extend(mems.tolist())
            all_ids.extend(ids.tolist())
            
    return np.vstack(all_features), np.array(all_memberships), all_ids

# ── Run Extraction ────────────────────────────────────────────────────────────
print("\nExtracting features from Public Dataset...")
pub_loader = DataLoader(pub_ds, batch_size=BATCH_SIZE, shuffle=False)
X_pub, y_pub, pub_ids = extract_ml_features(pub_loader, is_public=True)

print("Extracting features from Private Dataset...")
priv_loader = DataLoader(priv_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_drop_membership)
X_priv, _, priv_ids = extract_ml_features(priv_loader, is_public=False)

# ── Train Meta-Classifier ─────────────────────────────────────────────────────
print("\nTraining Random Forest Meta-Classifier on Public Data...")
# Using 500 trees and limited depth to prevent the attack itself from overfitting
clf = RandomForestClassifier(n_estimators=500, max_depth=10, random_state=42, n_jobs=-1)
clf.fit(X_pub, y_pub)

# Check feature importances
importances = clf.feature_importances_
feature_names = ['Loss', 'Entropy', 'Max Prob', 'Margin', 'Feature Norm', 'Correctness']
print("\nFeature Importances:")
for name, imp in zip(feature_names, importances):
    print(f"  {name}: {imp:.4f}")

# ── Evaluate on Pub Data ──────────────────────────────────────────────────────
print("\nEvaluating Meta-Classifier...")
pub_preds = clf.predict_proba(X_pub)[:, 1] # Probability of class 1 (Member)
fpr, tpr, _ = roc_curve(y_pub, pub_preds)
tpr_at_5fpr = tpr[fpr <= 0.05][-1]

print("="*50)
print(f" TPR @ 5% FPR (Meta-Classifier): {tpr_at_5fpr:.4f}")
print("="*50)

# ── Save Submission ───────────────────────────────────────────────────────────
print("\nPredicting on Private Data...")
priv_preds = clf.predict_proba(X_priv)[:, 1]

df = pd.DataFrame({"id": priv_ids, "score": priv_preds})
df.to_csv(OUTPUT_CSV, index=False)
print(f"Saved scores to {OUTPUT_CSV} ({len(df)} rows)")


import sys
import requests
from pathlib import Path
import os
api_key = os.getenv("API_KEY")
# ── config ────────────────────────────────────────────────────────────────────
BASE       = Path(__file__).parent
OUTPUT_CSV = BASE / "submission.csv"
BASE_URL   = "http://34.63.153.158"   # DO NOT CHANGE
API_KEY    = api_key  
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