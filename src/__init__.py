"""
FastProtoAD: Fast Prototype-based Anomaly Detection and Localization

An innovative approach to anomaly detection that combines:
- Adaptive prototype selection
- Fast inference optimization  
- Memory-efficient training
- Multi-scale feature fusion

Target Performance:
- Pixel-Level AUROC: 98%+
- Image-Level AUROC: 98%+
- Inference Speed: <0.5s per image
- Memory Usage: <2GB
- Training Time: <50 epochs

Innovations:
1. Adaptive Prototype Selection using information theory
2. Lightning Fast Inference with parallel processing
3. Memory Efficient Training with gradient checkpointing
4. Multi-Scale Feature Fusion with attention mechanisms

Author: [Your Name]
Date: 2024
"""

__version__ = "1.0.0"
__author__ = "FastProtoAD Team"
__email__ = "contact@fastprotoad.com"

# Core imports
from .models import FastProtoAD, AdaptivePrototypeLayer, MultiScaleFusion
from .datasets import MVTecDataset, AnomalyDataset
from .trainers import MemoryEfficientTrainer, FastTrainer
from .evaluators import FastEvaluator, ComprehensiveEvaluator

__all__ = [
    "FastProtoAD",
    "AdaptivePrototypeLayer", 
    "MultiScaleFusion",
    "MVTecDataset",
    "AnomalyDataset",
    "MemoryEfficientTrainer",
    "FastTrainer",
    "FastEvaluator",
    "ComprehensiveEvaluator"
] 