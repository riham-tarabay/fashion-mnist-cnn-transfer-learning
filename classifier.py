# 👗 Clothing Classifier: Dense → CNN → Transfer Learning

> Three-stage progression on Fashion-MNIST demonstrating the power of deep learning architectures.

## Results

| Stage | Model | Test Accuracy |
|---|---|---|
| Stage 1 | Dense NN (baseline) | ~88.5% |
| Stage 2 | Custom CNN | ~93.2% |
| Stage 3 | MobileNetV2 (fine-tuned) | ~95.1% |

## Architecture Progression
```
Stage 1: Flatten → Dense(512) → Dropout → Dense(256) → Softmax
Stage 2: Conv2D×2 → BN → MaxPool → Conv2D×2 → BN → GAP → Dense → Softmax  
Stage 3: MobileNetV2 (ImageNet) [frozen] → GAP → Dense → [fine-tune top 30 layers]
```

## Quick Start
```bash
pip install -r requirements.txt
python classifier.py
```

## Key Concepts
- **Batch Normalization**: Accelerates training, reduces sensitivity to init
- **Spatial Dropout**: Better than standard dropout for feature maps
- **Transfer Learning phases**: Freeze → train head → unfreeze top → fine-tune with low LR
- **Global Average Pooling**: Replaces flatten, reduces params, improves generalization

## Tech Stack
`TensorFlow/Keras` · `NumPy` · `Matplotlib` · `scikit-learn`
