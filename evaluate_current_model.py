#!/usr/bin/env python3
"""
Evaluate Current Trained Model

This script evaluates the current model and determines the best approach
to reach 95%+ AUROC.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import roc_auc_score
import os
import sys
from PIL import Image
import glob

sys.path.append('.')
from src.datasets import create_mvtec_transforms
from run_full_training import ImprovedAnomalyDataset, ImprovedAnomalyModel

def evaluate_model(model, data_loader, device):
    """Evaluate model on given data loader."""
    model.eval()
    all_pixel_preds = []
    all_pixel_targets = []
    all_global_preds = []
    all_global_targets = []
    
    with torch.no_grad():
        for images, targets, labels in data_loader:
            images = images.to(device)
            targets = targets.to(device)
            labels = labels.float().to(device)
            
            pixel_output, global_output = model(images)
            
            # Collect predictions for AUROC
            all_pixel_preds.extend(pixel_output.cpu().numpy().flatten())
            all_pixel_targets.extend(targets.cpu().numpy().flatten())
            all_global_preds.extend(global_output.cpu().numpy().flatten())
            all_global_targets.extend(labels.cpu().numpy())
    
    pixel_auc = roc_auc_score(all_pixel_targets, all_pixel_preds)
    global_auc = roc_auc_score(all_global_targets, all_global_preds)
    
    return pixel_auc, global_auc

def main():
    """Evaluate current model and provide recommendations."""
    print("🔍 Evaluating Current Model Performance")
    print("=" * 50)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_dir = '/content/drive/MyDrive/MVTec_AD'
    category = 'bottle'
    
    # Data
    _, val_transforms = create_mvtec_transforms()
    test_dataset = ImprovedAnomalyDataset(data_dir, 'test', val_transforms, category)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=2)
    
    # Model
    model = ImprovedAnomalyModel().to(device)
    
    print(f"📊 Test samples: {len(test_dataset)}")
    print(f"🖥️  Device: {device}")
    
    # Check available model files
    model_files = []
    if os.path.exists('best_model_bottle.pth'):
        model_files.append('best_model_bottle.pth')
    if os.path.exists('best_model_loss_bottle.pth'):
        model_files.append('best_model_loss_bottle.pth')
    
    print(f"\n📁 Available model files: {model_files}")
    
    # Evaluate each model
    results = {}
    
    for model_file in model_files:
        print(f"\n🔍 Evaluating {model_file}...")
        
        try:
            model.load_state_dict(torch.load(model_file, map_location=device))
            pixel_auc, global_auc = evaluate_model(model, test_loader, device)
            
            results[model_file] = {
                'pixel_auc': pixel_auc,
                'global_auc': global_auc
            }
            
            print(f"✅ {model_file}:")
            print(f"   Pixel AUROC: {pixel_auc:.4f}")
            print(f"   Global AUROC: {global_auc:.4f}")
            
        except Exception as e:
            print(f"❌ Error loading {model_file}: {e}")
    
    # Find best model
    if results:
        best_model = max(results.keys(), key=lambda x: results[x]['global_auc'])
        best_global_auc = results[best_model]['global_auc']
        best_pixel_auc = results[best_model]['pixel_auc']
        
        print(f"\n🏆 Best Model: {best_model}")
        print(f"🎯 Best Global AUROC: {best_global_auc:.4f}")
        print(f"🎯 Best Pixel AUROC: {best_pixel_auc:.4f}")
        
        # Recommendations
        print(f"\n💡 RECOMMENDATIONS:")
        
        if best_global_auc >= 0.95:
            print(f"✅ EXCELLENT! Model achieves 95%+ AUROC")
            print(f"🎯 Ready for evaluation and deployment")
        elif best_global_auc >= 0.90:
            print(f"🔄 GOOD performance, but can improve")
            print(f"🎯 Consider additional training with higher learning rate")
            print(f"🎯 Target: 95%+ AUROC")
        else:
            print(f"⚠️  NEEDS IMPROVEMENT")
            print(f"🎯 Continue training with higher learning rate")
            print(f"🎯 Target: 95%+ AUROC")
        
        # Specific recommendations
        if best_global_auc < 0.95:
            print(f"\n🚀 NEXT STEPS:")
            print(f"1. Load best model: {best_model}")
            print(f"2. Continue training with higher learning rate (5e-5)")
            print(f"3. Use CosineAnnealingLR with T_max=20")
            print(f"4. Add more regularization (dropout, weight decay)")
            print(f"5. Train for additional 20-30 epochs")
    
    else:
        print(f"\n❌ No valid model files found")
        print(f"🎯 Need to train model first")

if __name__ == "__main__":
    main() 