# -*- coding: utf-8 -*-
"""
Image Anomaly Detection and Localization for MVTec AD Dataset.

This script provides a complete, self-contained implementation for an image anomaly
detection model, specifically tailored for the MVTec AD dataset structure.
Version 8 (Final): Corrects a critical ValueError by ensuring the ground truth
masks are resized to the same dimensions as the model's output anomaly map.
This resolves the inconsistent number of samples error during evaluation.

Key components:
1.  **Backbone**: A pre-trained EfficientNet B4.
2.  **Clustering for Prototypes**: A hybrid "FINCH-seeded K-Means" approach.
3.  **Anomaly Score Calculation**: Generates anomaly map and scores.
4.  **Dataset Handling & Evaluation**: Correctly resizes masks to match model output,
    enabling a valid calculation of image-level and pixel-level AUROC scores.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader, Dataset
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
import numpy as np
from PIL import Image
import os
from tqdm import tqdm
import glob

# Helper function for our hybrid clustering approach
def hybrid_finch_seeded_kmeans(data, final_k=50):
    """
    Simulates the FINCH-seeding concept for stable K-Means initialization.
    """
    num_coarse_clusters = final_k * 2
    if len(data) < num_coarse_clusters:
        num_coarse_clusters = len(data)

    print(f"Step 1: Running coarse K-Means with K={num_coarse_clusters} to find initial seeds.")
    coarse_kmeans = KMeans(n_clusters=num_coarse_clusters, random_state=42, n_init='auto')
    coarse_kmeans.fit(data)
    initial_seeds = coarse_kmeans.cluster_centers_

    print(f"Step 2: Running final K-Means with K={final_k} using seeds from Step 1.")
    if len(initial_seeds) < final_k:
        final_k = len(initial_seeds)

    final_kmeans = KMeans(n_clusters=final_k, init=initial_seeds[:final_k], n_init=1, random_state=42)
    final_kmeans.fit(data)

    return final_kmeans.cluster_centers_, final_k

class MultiLevelFeatureExtractor(nn.Module):
    """
    Extracts feature maps from multiple levels of an EfficientNet B4 backbone.
    """
    def __init__(self):
        super(MultiLevelFeatureExtractor, self).__init__()
        effnet = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.DEFAULT)
        self.block1 = effnet.features[0:3]
        self.block2 = effnet.features[3:5]
        self.block3 = effnet.features[5:7]

    def forward(self, x):
        f1 = self.block1(x)
        f2 = self.block2(f1)
        f3 = self.block3(f2)
        
        f2_upsampled = F.interpolate(f2, size=f1.shape[2:], mode='bilinear', align_corners=False)
        f3_upsampled = F.interpolate(f3, size=f1.shape[2:], mode='bilinear', align_corners=False)
        
        return torch.cat([f1, f2_upsampled, f3_upsampled], dim=1)

class AnomalyModel(nn.Module):
    """
    The main model combining feature extraction and anomaly score calculation.
    """
    def __init__(self, num_prototypes, feature_dim):
        super(AnomalyModel, self).__init__()
        self.backbone = MultiLevelFeatureExtractor()
        
        total_in_channels = 48 + 88 + 280 # = 416
        self.feature_reducer = nn.Conv2d(in_channels=total_in_channels, out_channels=feature_dim, kernel_size=1, stride=1, padding=0)
        
        self.register_buffer('prototypes', torch.zeros(num_prototypes, feature_dim))

    def forward(self, x):
        with torch.no_grad():
            multi_level_features = self.backbone(x)
        
        reduced_features = self.feature_reducer(multi_level_features)
        reduced_features = F.normalize(reduced_features, p=2, dim=1)

        b, c, h, w = reduced_features.shape
        features_reshaped = reduced_features.permute(0, 2, 3, 1).reshape(b * h * w, c)
        
        similarity = torch.matmul(features_reshaped, self.prototypes.t())
        max_similarity, _ = torch.max(similarity, dim=1)
        anomaly_map = (1 - max_similarity).reshape(b, h, w)
        
        anomaly_map_upsampled = F.interpolate(anomaly_map.unsqueeze(1), size=x.size(2), mode='bilinear', align_corners=False).squeeze(1)
        
        image_score, _ = torch.max(anomaly_map.view(b, -1), dim=1)
        
        return anomaly_map_upsampled, image_score

class MVTecTestDataset(Dataset):
    """
    Custom dataset for the MVTec test set.
    """
    def __init__(self, root_dir, image_transform):
        self.image_transform = image_transform
        # <<< FIX IS HERE: Define a specific transform for masks
        self.mask_transform = transforms.Compose([
            transforms.Resize((380, 380)),
            transforms.ToTensor(),
        ])
        
        self.image_paths = []
        self.labels = []
        self.mask_paths = []

        subdirectories = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        for subdir in subdirectories:
            label = 0 if subdir == 'good' else 1
            subdir_path = os.path.join(root_dir, subdir)
            paths = sorted(glob.glob(os.path.join(subdir_path, '*.png')))
            self.image_paths.extend(paths)
            self.labels.extend([label] * len(paths))
            
            if label == 1:
                ground_truth_dir = os.path.join(os.path.dirname(root_dir), 'ground_truth', subdir)
                mask_files = [os.path.basename(p).replace('.png', '_mask.png') for p in paths]
                self.mask_paths.extend([os.path.join(ground_truth_dir, m) for m in mask_files])
            else:
                self.mask_paths.extend([None] * len(paths))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")
        image = self.image_transform(image)
        label = self.labels[idx]
        
        mask_path = self.mask_paths[idx]
        # <<< FIX IS HERE: Apply the correct mask transform
        if mask_path is None or not os.path.exists(mask_path):
            # For 'good' images, create a zero mask of the correct size
            mask = torch.zeros(1, 380, 380)
        else:
            # For anomalous images, load and resize the mask to 380x380
            mask = Image.open(mask_path)
            mask = self.mask_transform(mask)

        return image, label, mask.squeeze()

def get_dataloaders(root_path, category, batch_size=16):
    """Loads the MVTec AD dataset for a specific category."""
    print(f"Loading MVTec dataset for category: {category}")
    image_transform = transforms.Compose([
        transforms.Resize((380, 380)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_path = os.path.join(root_path, category, 'train')
    test_path = os.path.join(root_path, category, 'test')

    train_dataset = datasets.ImageFolder(root=train_path, transform=image_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)

    test_dataset = MVTecTestDataset(root_dir=test_path, image_transform=image_transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    return train_loader, test_loader

def create_prototypes(model, train_loader, feature_dim, num_prototypes):
    """
    Generates prototypes by extracting features from normal images and clustering them.
    """
    model.eval()
    all_features = []
    
    print("Step 1: Extracting features from all normal training images...")
    with torch.no_grad():
        for images, _ in tqdm(train_loader):
            images = images.to(device)
            multi_level_features = model.backbone(images)
            reduced_features = model.feature_reducer(multi_level_features)
            reduced_features = F.normalize(reduced_features, p=2, dim=1)
            b, c, h, w = reduced_features.shape
            features_reshaped = reduced_features.permute(0, 2, 3, 1).reshape(b * h * w, c)
            sample_indices = torch.randperm(features_reshaped.size(0))[:1000]
            all_features.append(features_reshaped[sample_indices].cpu().numpy())

    all_features = np.concatenate(all_features, axis=0)
    print(f"Total features collected for clustering: {all_features.shape[0]}")
    
    print("\nStep 2: Performing Hybrid K-Means clustering to create prototypes...")
    prototypes_np, final_k = hybrid_finch_seeded_kmeans(all_features, final_k=num_prototypes)
    print(f"Clustering complete. Generated {final_k} prototypes.")
    
    model.prototypes.data = torch.from_numpy(prototypes_np).to(device)
    torch.save(model.prototypes, 'prototypes.pt')
    print("Prototypes have been generated and saved to 'prototypes.pt'")

def evaluate(model, test_loader):
    """
    Evaluates the model on the test set in a memory-efficient manner.
    """
    if not os.path.exists('prototypes.pt'):
        print("Error: 'prototypes.pt' not found. Please generate prototypes first.")
        return
        
    model.prototypes = torch.load('prototypes.pt').to(device)
    model.eval()
    
    all_img_scores = []
    all_img_labels = []
    pixel_scores_batches = []
    pixel_labels_batches = []

    print("\nEvaluating model on the test set...")
    with torch.no_grad():
        for images, labels, masks in tqdm(test_loader):
            images = images.to(device)
            
            anomaly_map, image_score = model(images)
            
            all_img_scores.extend(image_score.cpu().numpy())
            all_img_labels.extend(labels.numpy())

            pixel_scores_batches.append(anomaly_map.cpu().numpy().flatten())
            pixel_labels_batches.append(masks.numpy().flatten())
            
    image_auroc = roc_auc_score(all_img_labels, all_img_scores)
    
    print("Concatenating pixel-level results for final AUROC calculation...")
    all_pixel_scores = np.concatenate(pixel_scores_batches)
    all_pixel_labels = np.concatenate(pixel_labels_batches)

    pixel_auroc = roc_auc_score(all_pixel_labels.astype(int), all_pixel_scores)

    print("-" * 30)
    print("Evaluation complete.")
    print(f"Image-level AUROC: {image_auroc:.4f}")
    print(f"Pixel-level AUROC: {pixel_auroc:.4f}")
    print("-" * 30)


if __name__ == '__main__':
    # --- Configuration ---
    DATASET_ROOT = "/content/drive/MyDrive/MVTec_AD"
    CATEGORY = "carpet"
    
    FEATURE_DIM = 128
    NUM_PROTOTYPES = 100
    BATCH_SIZE = 8
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Initialize Model and Dataloaders ---
    model = AnomalyModel(num_prototypes=NUM_PROTOTYPES, feature_dim=FEATURE_DIM).to(device)
    train_loader, test_loader = get_dataloaders(root_path=DATASET_ROOT, category=CATEGORY, batch_size=BATCH_SIZE)

    # --- Run Prototype Generation and Evaluation ---
    create_prototypes(model, train_loader, feature_dim=FEATURE_DIM, num_prototypes=NUM_PROTOTYPES)
    evaluate(model, test_loader)

