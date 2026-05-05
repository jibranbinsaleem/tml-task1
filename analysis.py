import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18
import torchvision.transforms as transforms
import torch.nn.functional as F
from sklearn.metrics import roc_curve

# --- Setup & Dataset Classes ---
BASE = Path(__file__).parent
PUB_PATH = BASE / "pub.pt"
MODEL_PATH = BASE / "model.pt"

class TaskDataset(Dataset):
    def __init__(self, transform=None):
        self.ids, self.imgs, self.labels = [], [], []
        self.transform = transform
    def __getitem__(self, index):
        id_, img = self.ids[index], self.imgs[index]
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

MEAN, STD = [0.7406, 0.5331, 0.7059], [0.1491, 0.1864, 0.1301]
transform = transforms.Compose([
    transforms.Resize(32),
    transforms.Normalize(mean=MEAN, std=STD),
])

print("Loading data and model...")
pub_ds = torch.load(PUB_PATH, weights_only=False)
pub_ds.transform = transform
# Use small batch size to prevent local OOM
loader = DataLoader(pub_ds, batch_size=32, shuffle=False) 

# device = torch.device("cpu") # Force CPU to avoid CUDA OOM locally

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


model = resnet18(weights=None)
model.conv1 = torch.nn.Conv2d(3, 64, 3, 1, 1, bias=False)
model.maxpool = torch.nn.Identity()
model.fc = torch.nn.Linear(512, 9)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# --- The "Hook" to grab internal features ---
activation = {}
def get_activation(name):
    def hook(model, input, output):
        # The output of avgpool is [batch, 512, 1, 1]. Squeeze it to [batch, 512]
        activation[name] = output.squeeze()
    return hook

# Attach the hook to the layer right before model.fc
model.avgpool.register_forward_hook(get_activation('avgpool'))

# --- Collect White-Box Diagnostics ---
print("Running White-Box Feature Analysis...")
memberships, feature_norms, grad_norms = [], [], []

with torch.no_grad():
    for ids, imgs, labels, mems in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        
        # Forward pass triggers the hook
        logits = model(imgs)
        probs = F.softmax(logits, dim=1)
        
        # 1. Get the 512-D features from the hook
        feats = activation['avgpool']
        
        # 2. Calculate Feature L2 Norm (Length of the vector)
        f_norm = feats.norm(p=2, dim=1)
        
        # 3. Calculate Approximate Gradient Norm of the last layer
        # Formula: ||probs - one_hot|| * ||features||
        correct_probs = probs[torch.arange(len(labels)), labels]
        error_magnitude = 1.0 - correct_probs
        g_norm = error_magnitude * f_norm
        
        memberships.extend(mems.tolist())
        feature_norms.extend(f_norm.cpu().tolist())
        grad_norms.extend(g_norm.cpu().tolist())

m_arr = np.array(memberships)
fn_arr = np.array(feature_norms)
gn_arr = np.array(grad_norms)

# --- Evaluate TPR @ 5% FPR ---
def evaluate(name, scores, membership):
    fpr, tpr, _ = roc_curve(membership, scores)
    # Check both directions (sometimes members have HIGHER norms, sometimes LOWER)
    tpr_at_5_pos = tpr[fpr <= 0.05][-1]
    
    fpr_neg, tpr_neg, _ = roc_curve(membership, -scores)
    tpr_at_5_neg = tpr_neg[fpr_neg <= 0.05][-1]
    
    best_tpr = max(tpr_at_5_pos, tpr_at_5_neg)
    direction = "Higher is member" if tpr_at_5_pos > tpr_at_5_neg else "Lower is member"
    
    print(f"\n{name}:")
    print(f"  TPR@5%FPR: {best_tpr:.4f} ({direction})")
    print(f"  Members Mean:     {scores[m_arr==1].mean():.4f}")
    print(f"  Non-Members Mean: {scores[m_arr==0].mean():.4f}")

evaluate("Feature L2 Norm", fn_arr, m_arr)
evaluate("Approx Gradient Norm", gn_arr, m_arr)