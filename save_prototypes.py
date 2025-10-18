# save_prototypes.py
import torch, numpy as np
from torch.utils.data import DataLoader
from run_full_training import ImprovedAnomalyDataset, ImprovedAnomalyModel
from sklearn.cluster import KMeans
from torchvision import transforms

device = 'cuda' if torch.cuda.is_available() else 'cpu'
data_dir = '/MVTec_AD'
category = 'bottle'  # change as needed

# same light transform as training
train_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.1, 0.1, 0.1, 0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],[0.229, 0.224, 0.225])
])
train_dataset = ImprovedAnomalyDataset(data_dir, 'train', train_transforms, category)
loader = DataLoader(train_dataset, batch_size=8, shuffle=False)

model = ImprovedAnomalyModel(min_prototypes=20).to(device)
model.eval()  # weights should be at least roughly trained (load if you have)
model.load_state_dict(torch.load('best_model_bottle.pth'))

feats_all = []
with torch.no_grad():
    for imgs, _, _ in loader:
        imgs = imgs.to(device)
        f = model.backbone.extract_features(imgs)
        f = model.feature_extractor(f)
        B, C, H, W = f.shape
        f = f.permute(0,2,3,1).reshape(-1, C)
        f = f / (f.norm(dim=1, keepdim=True)+1e-8)  # L2 normalize
        feats_all.append(f.cpu().numpy())
feats_all = np.concatenate(feats_all, axis=0)

k = 20  # prototypes count (adjust later)
kmeans = KMeans(n_clusters=k, random_state=0, n_init=10).fit(feats_all)
prototypes = kmeans.cluster_centers_.astype(np.float32)
np.save(f'{category}_prototypes_k{k}.npy', prototypes)
print(f"Saved {k} prototypes to {category}_prototypes_k{k}.npy")
