# Semi-Supervised Multi-Label Classification for Remote Sensing Images

This repository implements semi-supervised learning methods for multi-label and multi-class classification of land use/land cover in remote sensing images using Convolutional Autoencoders (CAE) and Predictive Clustering Trees (PCT).

This work is based on the research presented in:

> Marjan Stoimchev, Jurica Levatić, Dragi Kocev, and Sašo Džeroski. **"Semi-Supervised Multi-Label Classification of Land Use/Land Cover in Remote Sensing Images With Predictive Clustering Trees and Ensembles."** *IEEE Transactions on Geoscience and Remote Sensing*, vol. 62, pp. 1-16, 2024. DOI: [10.1109/TGRS.2024.3426981](https://ieeexplore.ieee.org/document/10595459)

## Overview

This repository provides:

1. **Convolutional Autoencoder (CAE)** - Deep learning feature extractor with a two-step semi-supervised learning framework:
   - **Step 1**: Self-supervised reconstruction on unlabeled data
   - **Step 2**: Supervised fine-tuning on labeled data

2. **Predictive Clustering Trees (PCT)** - Integration with [CLUS+](https://github.com/knowledge-technologies/clus) for semi-supervised multi-label classification

3. **Comprehensive evaluation pipeline** - Scripts for training, evaluation, and metrics calculation

## Repository Structure

```
semi_supervised_learning/
├── models/                      # Deep learning models
│   ├── __init__.py
│   └── cae.py                   # Convolutional Autoencoder implementation
│
├── configs/                     # Dataset configurations
│   ├── __init__.py
│   └── config.py                # Dataset definitions and parameters
│
├── run_clus.py                  # Main ARFF generation script for CLUS
├── run_clus_v2.py               # Alternative CLUS runner
├── calculate_metrics.py         # Metrics calculation from CLUS predictions
│
├── run_pct_ssl.sh               # PCT semi-supervised learning execution
├── run_forest_ssl.sh            # Random Forest SSL execution
│
├── arffs/                       # Generated ARFF files (not in git)
│   ├── PCT/
│   └── RForest/
│
├── mcc_results_clus/            # Multi-class classification results
├── mlc_results_clus/            # Multi-label classification results
│
└── README.md                    # This file
```

## Methodology

### Two-Step SSL Framework with CAE

The Convolutional Autoencoder implements a two-step semi-supervised learning process:

#### Step 1: Self-Supervised Pre-training (Reconstruction)

```python
from models import ConvolutionalAutoencoder
import torch
import torch.nn.functional as F

# Initialize model
model = ConvolutionalAutoencoder(
    input_channels=3,
    latent_dim=512,
    n_classes=17,
    image_size=224,
    task='mlc'  # 'mlc' for multi-label, 'mcc' for multi-class
)

# Set to reconstruction mode
model.train_reconstruction()

# Train on unlabeled data
for images in unlabeled_dataloader:
    reconstructed = model(images)
    loss = F.mse_loss(reconstructed, images)
    # ... backpropagation
```

#### Step 2: Supervised Fine-tuning (Classification)

```python
# Set to classification mode
model.train_classification(freeze_encoder=False)

# Train on labeled data
for images, labels in labeled_dataloader:
    predictions = model(images)

    # Multi-label: Binary Cross-Entropy
    if task == 'mlc':
        loss = F.binary_cross_entropy_with_logits(predictions, labels)

    # Multi-class: Cross-Entropy
    elif task == 'mcc':
        loss = F.cross_entropy(predictions, labels)

    # ... backpropagation
```

### Feature Extraction for CLUS

After training the CAE, extract features for use with CLUS:

```python
# Extract features
model.eval()
with torch.no_grad():
    features = model.encode(images)  # Shape: (batch_size, latent_dim)

# Save for CLUS processing
import numpy as np
np.save('features.npy', features.cpu().numpy())
```

## Supported Datasets

### Multi-Label Classification (MLC)

| Dataset | Classes | Image Size | Extension |
|---------|---------|------------|-----------|
| UCM_mlc | 17 | 224×224 | .tif |
| AID_mlc | 17 | 224×224 | .jpg |
| DFC_15 | 8 | 224×224 | .png |
| Ankara | 63 | 224×224 | .bmp |
| MLRSNet | 60 | 224×224 | .jpg |

### Multi-Class Classification (MCC)

| Dataset | Classes | Image Size | Extension |
|---------|---------|------------|-----------|
| OPTIMAL-31 | 31 | 224×224 | .jpg |
| UCM_mcc | 21 | 224×224 | .tif |
| RSSCN7 | 7 | 224×224 | .jpg |
| AID_mcc | 30 | 224×224 | .jpg |
| RESISC45 | 45 | 224×224 | .jpg |

## Prerequisites

### 1. Python Dependencies

```bash
pip install -r requirements.txt
```

Required packages:
- PyTorch >= 1.9.0
- NumPy >= 1.19.0
- Pandas >= 1.2.0
- scikit-learn >= 0.24.0
- tqdm

### 2. CLUS+ Setup (Optional - for PCT/RForest methods)

To use Predictive Clustering Trees:

```bash
# Clone CLUS+ repository
git clone https://github.com/knowledge-technologies/clus.git

# Navigate and build
cd clus/ClusProject
mvn clean package

# Copy JAR to expected location
mkdir -p ../Clus_plus
cp target/clus-*-deps.jar ../Clus_plus/Clus.jar
```

### 3. Java Runtime (for CLUS)

- Java 1.8 JDK or JRE

## Usage

### Training the CAE Model

#### 1. Pre-training (Reconstruction on Unlabeled Data)

```python
import torch
import torch.nn as nn
import torch.optim as optim
from models import ConvolutionalAutoencoder
from torch.utils.data import DataLoader

# Initialize model
model = ConvolutionalAutoencoder(
    input_channels=3,
    latent_dim=512,
    n_classes=17,
    task='mlc'
).cuda()

# Set reconstruction mode
model.train_reconstruction()

# Optimizer for reconstruction
optimizer = optim.Adam(model.get_trainable_parameters(), lr=1e-3)
criterion = nn.MSELoss()

# Training loop
for epoch in range(num_epochs):
    for images in unlabeled_dataloader:
        images = images.cuda()

        # Forward pass
        reconstructed = model(images)
        loss = criterion(reconstructed, images)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Save encoder weights
model.save_encoder('checkpoints/encoder_pretrained.pth')
```

#### 2. Fine-tuning (Classification on Labeled Data)

```python
# Load pre-trained encoder (optional)
model.load_encoder('checkpoints/encoder_pretrained.pth')

# Set classification mode
model.train_classification(freeze_encoder=False)

# Optimizer for classification
optimizer = optim.Adam(model.get_trainable_parameters(), lr=1e-4)

# Loss function
if task == 'mlc':
    criterion = nn.BCEWithLogitsLoss()
else:  # mcc
    criterion = nn.CrossEntropyLoss()

# Training loop
for epoch in range(num_epochs):
    for images, labels in labeled_dataloader:
        images, labels = images.cuda(), labels.cuda()

        # Forward pass
        predictions = model(images)
        loss = criterion(predictions, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Save complete model
model.save_model('checkpoints/model_finetuned.pth')
```

### Feature Extraction for CLUS

Extract features using the trained encoder:

```python
# Set to evaluation mode
model.eval()

features_list = []
labels_list = []

with torch.no_grad():
    for images, labels in dataloader:
        images = images.cuda()

        # Extract features
        features = model.encode(images)

        features_list.append(features.cpu().numpy())
        labels_list.append(labels.numpy())

# Save features
import numpy as np
features = np.vstack(features_list)
labels = np.vstack(labels_list)

np.save('features/train_features.npy', features)
np.save('features/train_labels.npy', labels)
```

### Generate ARFF Files for CLUS

Configure and run the ARFF generation script:

```python
# In run_clus.py, configure at the bottom:

config = {
    "arffs_path": 'arffs',
    'data_path': 'features',
    'dataset': 'UCM_mcc',
    'model_name': 'deit-base',
    'fraction_labeled': 5,       # Percentage of labeled data
    'method': 'PCT',             # PCT or RForest
    'learning_setting': 'ssl',   # ssl or sl
    'learning_task': 'mcc',      # mcc or mlc
    'seed': 42
}

cs = CreateSettingsSSL(**config)
cs.create()
```

Run:
```bash
python run_clus.py
```

### Execute CLUS for PCT/RForest

Run semi-supervised learning with PCT:

```bash
bash run_pct_ssl.sh
```

Run semi-supervised learning with Random Forest:

```bash
bash run_forest_ssl.sh
```

### Calculate Evaluation Metrics

After CLUS generates predictions, calculate metrics:

```python
# Edit calculate_metrics.py to configure:

learning_task = "mcc"  # or "mlc"
dataset = "UCM_mcc"
learnings = ["sl", "ssl"]
learnning_approaches = ["PCT"]  # or ["RForest"]
fractions_labeled = [0.01, 0.05, 0.10, 0.25]
seeds = [0, 1, 42]

# Run
python calculate_metrics.py
```

## Evaluation Metrics

### Multi-Label Classification (MLC)

- Ranking Loss
- One Error
- Coverage Error
- Average AUPRC (Area Under Precision-Recall Curve)
- Weighted AUPRC
- Micro/Macro F1, Precision, Recall
- Subset Accuracy
- Hamming Loss
- ML F1, Precision, Recall (sample-averaged)

### Multi-Class Classification (MCC)

- Micro/Macro F1, Precision, Recall
- Accuracy
- Hamming Loss
- AUPRC (macro-averaged)

## Model Architecture Details

### CAE Encoder

```
Input (224×224×3)
    ↓
Conv Block 1: 2× Conv(64) + MaxPool → 112×112×64
    ↓
Conv Block 2: 2× Conv(128) + MaxPool → 56×56×128
    ↓
Conv Block 3: 3× Conv(256) + MaxPool → 28×28×256
    ↓
Conv Block 4: 3× Conv(512) + MaxPool → 14×14×512
    ↓
Conv Block 5: 3× Conv(512) + MaxPool → 7×7×512
    ↓
Flatten → FC(2048) → FC(latent_dim)
    ↓
Latent Features (512-D)
```

### CAE Decoder

```
Latent Features (512-D)
    ↓
FC(2048) → FC(25088) → Reshape(7×7×512)
    ↓
DeConv Block 5: 3× DeConv(512) + Upsample → 14×14×512
    ↓
DeConv Block 4: 3× DeConv(512→256) + Upsample → 28×28×256
    ↓
DeConv Block 3: 3× DeConv(256→128) + Upsample → 56×56×128
    ↓
DeConv Block 2: 2× DeConv(128→64) + Upsample → 112×112×64
    ↓
DeConv Block 1: 2× DeConv(64→3) + Upsample → 224×224×3
    ↓
Reconstructed Image
```

### CAE Classifier

```
Latent Features (512-D)
    ↓
FC(1024) + ReLU + Dropout(0.5)
    ↓
FC(512) + ReLU + Dropout(0.5)
    ↓
FC(n_classes)
    ↓
Predictions (n_classes)
```

## Configuration

### Dataset Configuration (configs/config.py)

```python
@dataclass
class DatasetConfig:
    image_size: int
    n_classes: int
    extension: str

class ConfigSelector(BaseConfig):
    def get_dataset_config(self):
        datasets = {
            "mlc": {
                "UCM_mlc": DatasetConfig(image_size=224, n_classes=17, extension="tif"),
                "AID_mlc": DatasetConfig(image_size=224, n_classes=17, extension="jpg"),
                # ... more datasets
            },
            "mcc": {
                "OPTIMAL-31": DatasetConfig(image_size=224, n_classes=31, extension="jpg"),
                "UCM_mcc": DatasetConfig(image_size=224, n_classes=21, extension="tif"),
                # ... more datasets
            }
        }
        return datasets[self.learning_task][self.dataset]
```

## Directory Structure for Data

```
semi_supervised_learning/
│
├── features/                    # Feature storage
│   ├── <dataset>/
│   │   └── <model_name>/
│   │       ├── labeled/
│   │       │   └── fraction_<X>/
│   │       │       └── seed_<Y>/
│   │       │           ├── features.npy
│   │       │           └── labels.npy
│   │       ├── unlabeled/
│   │       │   └── fraction_<X>/
│   │       │       └── seed_<Y>/
│   │       │           ├── features.npy
│   │       │           └── labels.npy
│   │       └── test/
│   │           └── fraction_<X>/
│   │               └── seed_<Y>/
│   │                   ├── features.npy
│   │                   └── labels.npy
│
├── arffs/                       # ARFF outputs
│   ├── PCT/
│   │   └── <dataset>/
│   │       └── <model_name>/
│   │           └── fraction_<X>/
│   │               └── seed_<Y>/
│   │                   ├── labeled_features.arff
│   │                   ├── unlabeled_features.arff
│   │                   ├── test_features.arff
│   │                   └── <ssl|sl>/
│   │                       └── features.s
│   └── RForest/
│       └── (same structure)
│
├── mcc_results_clus/            # MCC evaluation results
└── mlc_results_clus/            # MLC evaluation results
```

## Troubleshooting

### Issue: CUDA out of memory

**Solution**: Reduce batch size or use a smaller latent dimension:

```python
model = ConvolutionalAutoencoder(latent_dim=256)  # Reduce from 512
```

### Issue: Overfitting during fine-tuning

**Solution**: Increase dropout rate or freeze encoder:

```python
model.train_classification(freeze_encoder=True)  # Freeze encoder weights
```

### Issue: Poor reconstruction quality

**Solution**: Train longer or adjust learning rate:

```python
optimizer = optim.Adam(model.get_trainable_parameters(), lr=1e-4)  # Lower LR
```

### Issue: CLUS jar not found

**Solution**: Ensure CLUS is at `../Clus_plus/Clus.jar`:

```bash
ls ../Clus_plus/Clus.jar
```

## Citation

If you use this code in your research, please cite:

```bibtex
@ARTICLE{10595459,
  author={Stoimchev, Marjan and Levatić, Jurica and Kocev, Dragi and Džeroski, Sašo},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  title={Semi-Supervised Multi-Label Classification of Land Use/Land Cover in Remote Sensing Images With Predictive Clustering Trees and Ensembles},
  year={2024},
  volume={62},
  number={},
  pages={1-16},
  keywords={Task analysis;Random forests;Feature extraction;Data models;Predictive models;Deep learning;Accuracy;Convolutional autoencoders (CAEs);multiclass classification (MCC);multi-label classification (MLC);remote sensing (RS) images;self-supervised learning;semi-supervised learning (SSL);tree ensembles},
  doi={10.1109/TGRS.2024.3426981}
}
```

If you use CLUS+ in your research, please also cite:

```
Knowledge Technologies Department, Jožef Stefan Institute
CLUS+: https://github.com/knowledge-technologies/clus
```

## License

This repository is provided for research purposes. Refer to the [CLUS+ repository](https://github.com/knowledge-technologies/clus) for CLUS licensing information.

## Contact

For issues related to:
- **CLUS+ software**: See [CLUS+ GitHub Issues](https://github.com/knowledge-technologies/clus/issues)
- **This repository**: Open an issue on the [GitHub repository](https://github.com/marjanstoimchev/SSLMLC_RemoteSensing)

## Acknowledgments

This work builds upon the CLUS+ framework developed by the Knowledge Technologies Department at Jožef Stefan Institute. We thank the CLUS+ team for making their software available.

## References

- CLUS+ Repository: https://github.com/knowledge-technologies/clus
- IEEE Paper: https://ieeexplore.ieee.org/document/10595459
- WEKA ARFF Format: https://waikato.github.io/weka-wiki/formats_and_processing/arff_stable/
