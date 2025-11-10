"""
Convolutional Autoencoder (CAE) for Semi-Supervised Learning

This module implements a Convolutional Autoencoder with a two-step learning process:
1. Self-supervised reconstruction on unlabeled data
2. Supervised fine-tuning on labeled data

Based on the paper:
"Semi-Supervised Multi-Label Classification of Land Use/Land Cover in Remote Sensing
Images With Predictive Clustering Trees and Ensembles"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class CAEEncoder(nn.Module):
    """
    Convolutional Encoder for feature extraction from remote sensing images.

    The encoder uses a series of convolutional layers with batch normalization
    and max pooling to progressively reduce spatial dimensions while increasing
    feature depth.

    Args:
        input_channels (int): Number of input image channels (default: 3 for RGB)
        latent_dim (int): Dimension of the latent feature representation (default: 512)
        image_size (int): Input image size (assumes square images) (default: 224)
    """

    def __init__(self, input_channels: int = 3, latent_dim: int = 512, image_size: int = 224):
        super(CAEEncoder, self).__init__()

        self.input_channels = input_channels
        self.latent_dim = latent_dim
        self.image_size = image_size

        # Convolutional layers with batch normalization
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 224 -> 112
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 112 -> 56
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 56 -> 28
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 28 -> 14
        )

        self.conv5 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 14 -> 7
        )

        # Calculate flattened dimension
        self.flat_dim = 512 * 7 * 7

        # Fully connected layer to latent representation
        self.fc = nn.Sequential(
            nn.Linear(self.flat_dim, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(2048, latent_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the encoder.

        Args:
            x (torch.Tensor): Input images of shape (batch_size, channels, height, width)

        Returns:
            torch.Tensor: Latent feature representation of shape (batch_size, latent_dim)
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)

        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc(x)

        return x


class CAEDecoder(nn.Module):
    """
    Convolutional Decoder for image reconstruction.

    The decoder mirrors the encoder architecture, using transposed convolutions
    to upsample the latent representation back to the original image dimensions.

    Args:
        latent_dim (int): Dimension of the latent feature representation (default: 512)
        output_channels (int): Number of output image channels (default: 3 for RGB)
        image_size (int): Output image size (assumes square images) (default: 224)
    """

    def __init__(self, latent_dim: int = 512, output_channels: int = 3, image_size: int = 224):
        super(CAEDecoder, self).__init__()

        self.latent_dim = latent_dim
        self.output_channels = output_channels
        self.image_size = image_size

        # Calculate flattened dimension
        self.flat_dim = 512 * 7 * 7

        # Fully connected layer from latent to convolutional
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(2048, self.flat_dim),
            nn.ReLU(inplace=True)
        )

        # Transposed convolutional layers for upsampling
        self.deconv5 = nn.Sequential(
            nn.ConvTranspose2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.deconv4 = nn.Sequential(
            nn.ConvTranspose2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(512, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, output_channels, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid()  # Output in [0, 1] range for image reconstruction
        )

        # Upsampling layers
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the decoder.

        Args:
            x (torch.Tensor): Latent representation of shape (batch_size, latent_dim)

        Returns:
            torch.Tensor: Reconstructed images of shape (batch_size, channels, height, width)
        """
        x = self.fc(x)
        x = x.view(x.size(0), 512, 7, 7)  # Reshape to feature maps

        x = self.deconv5(x)
        x = self.upsample(x)  # 7 -> 14

        x = self.deconv4(x)
        x = self.upsample(x)  # 14 -> 28

        x = self.deconv3(x)
        x = self.upsample(x)  # 28 -> 56

        x = self.deconv2(x)
        x = self.upsample(x)  # 56 -> 112

        x = self.deconv1(x)
        x = self.upsample(x)  # 112 -> 224

        return x


class CAEClassifier(nn.Module):
    """
    Classification head for supervised fine-tuning.

    This classifier is attached to the encoder's latent representation
    for multi-label or multi-class classification tasks.

    Args:
        latent_dim (int): Dimension of the latent feature representation (default: 512)
        n_classes (int): Number of output classes
        task (str): Classification task type - 'mlc' for multi-label or 'mcc' for multi-class (default: 'mlc')
        dropout (float): Dropout rate (default: 0.5)
    """

    def __init__(self, latent_dim: int = 512, n_classes: int = 17, task: str = 'mlc', dropout: float = 0.5):
        super(CAEClassifier, self).__init__()

        self.latent_dim = latent_dim
        self.n_classes = n_classes
        self.task = task

        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the classifier.

        Args:
            x (torch.Tensor): Latent features of shape (batch_size, latent_dim)

        Returns:
            torch.Tensor: Class predictions of shape (batch_size, n_classes)
                         For MLC: raw logits (use sigmoid for probabilities)
                         For MCC: raw logits (use softmax for probabilities)
        """
        return self.classifier(x)


class ConvolutionalAutoencoder(nn.Module):
    """
    Complete Convolutional Autoencoder for Semi-Supervised Learning.

    This model implements a two-step SSL framework:

    Step 1 - Self-Supervised Pre-training:
        - Train encoder + decoder on unlabeled data for image reconstruction
        - Loss: MSE between input and reconstructed images

    Step 2 - Supervised Fine-tuning:
        - Freeze decoder, fine-tune encoder + classifier on labeled data
        - Loss: BCE for multi-label or CE for multi-class classification

    Args:
        input_channels (int): Number of input image channels (default: 3)
        latent_dim (int): Dimension of the latent feature representation (default: 512)
        n_classes (int): Number of output classes (default: 17)
        image_size (int): Input image size (default: 224)
        task (str): Classification task - 'mlc' or 'mcc' (default: 'mlc')

    Example:
        >>> # Step 1: Pre-training (reconstruction)
        >>> model = ConvolutionalAutoencoder(n_classes=17, task='mlc')
        >>> model.train_reconstruction()
        >>>
        >>> # Train on unlabeled data
        >>> for images in unlabeled_dataloader:
        >>>     reconstructed = model(images)
        >>>     loss = F.mse_loss(reconstructed, images)
        >>>     # ... backprop
        >>>
        >>> # Step 2: Fine-tuning (classification)
        >>> model.train_classification()
        >>>
        >>> # Train on labeled data
        >>> for images, labels in labeled_dataloader:
        >>>     predictions = model(images)
        >>>     loss = F.binary_cross_entropy_with_logits(predictions, labels)  # for MLC
        >>>     # ... backprop
    """

    def __init__(
        self,
        input_channels: int = 3,
        latent_dim: int = 512,
        n_classes: int = 17,
        image_size: int = 224,
        task: str = 'mlc'
    ):
        super(ConvolutionalAutoencoder, self).__init__()

        self.input_channels = input_channels
        self.latent_dim = latent_dim
        self.n_classes = n_classes
        self.image_size = image_size
        self.task = task

        # Initialize components
        self.encoder = CAEEncoder(input_channels, latent_dim, image_size)
        self.decoder = CAEDecoder(latent_dim, input_channels, image_size)
        self.classifier = CAEClassifier(latent_dim, n_classes, task)

        # Training mode: 'reconstruction' or 'classification'
        self.mode = 'reconstruction'

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the autoencoder.

        Behavior depends on the current mode:
        - 'reconstruction': Returns reconstructed images
        - 'classification': Returns class predictions

        Args:
            x (torch.Tensor): Input images of shape (batch_size, channels, height, width)

        Returns:
            torch.Tensor: Output based on current mode
        """
        # Encode
        latent = self.encoder(x)

        if self.mode == 'reconstruction':
            # Decode for reconstruction
            return self.decoder(latent)
        elif self.mode == 'classification':
            # Classify
            return self.classifier(latent)
        else:
            raise ValueError(f"Invalid mode: {self.mode}. Use 'reconstruction' or 'classification'")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract latent features from input images.

        Args:
            x (torch.Tensor): Input images

        Returns:
            torch.Tensor: Latent features
        """
        return self.encoder(x)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct images from latent features.

        Args:
            latent (torch.Tensor): Latent features

        Returns:
            torch.Tensor: Reconstructed images
        """
        return self.decoder(latent)

    def classify(self, x: torch.Tensor) -> torch.Tensor:
        """
        Classify input images.

        Args:
            x (torch.Tensor): Input images

        Returns:
            torch.Tensor: Class predictions
        """
        latent = self.encoder(x)
        return self.classifier(latent)

    def train_reconstruction(self):
        """
        Set model to reconstruction mode for SSL pre-training.
        Enables training of encoder and decoder.
        """
        self.mode = 'reconstruction'
        self.encoder.train()
        self.decoder.train()
        self.classifier.eval()

    def train_classification(self, freeze_encoder: bool = False):
        """
        Set model to classification mode for supervised fine-tuning.

        Args:
            freeze_encoder (bool): Whether to freeze encoder weights (default: False)
        """
        self.mode = 'classification'

        if freeze_encoder:
            self.encoder.eval()
            for param in self.encoder.parameters():
                param.requires_grad = False
        else:
            self.encoder.train()

        self.decoder.eval()
        self.classifier.train()

    def get_trainable_parameters(self):
        """
        Get trainable parameters based on current mode.

        Returns:
            iterator: Trainable parameters
        """
        if self.mode == 'reconstruction':
            return list(self.encoder.parameters()) + list(self.decoder.parameters())
        elif self.mode == 'classification':
            params = list(self.classifier.parameters())
            if any(p.requires_grad for p in self.encoder.parameters()):
                params += list(self.encoder.parameters())
            return params
        else:
            return self.parameters()

    def save_encoder(self, path: str):
        """
        Save encoder weights after pre-training.

        Args:
            path (str): Path to save the encoder weights
        """
        torch.save(self.encoder.state_dict(), path)

    def load_encoder(self, path: str):
        """
        Load pre-trained encoder weights.

        Args:
            path (str): Path to the encoder weights
        """
        self.encoder.load_state_dict(torch.load(path))

    def save_model(self, path: str):
        """
        Save complete model state.

        Args:
            path (str): Path to save the model
        """
        torch.save({
            'encoder': self.encoder.state_dict(),
            'decoder': self.decoder.state_dict(),
            'classifier': self.classifier.state_dict(),
            'config': {
                'input_channels': self.input_channels,
                'latent_dim': self.latent_dim,
                'n_classes': self.n_classes,
                'image_size': self.image_size,
                'task': self.task
            }
        }, path)

    def load_model(self, path: str):
        """
        Load complete model state.

        Args:
            path (str): Path to the model checkpoint
        """
        checkpoint = torch.load(path)
        self.encoder.load_state_dict(checkpoint['encoder'])
        self.decoder.load_state_dict(checkpoint['decoder'])
        self.classifier.load_state_dict(checkpoint['classifier'])


if __name__ == "__main__":
    # Example usage and testing
    print("Testing Convolutional Autoencoder...")

    # Create model for multi-label classification with 17 classes
    model = ConvolutionalAutoencoder(
        input_channels=3,
        latent_dim=512,
        n_classes=17,
        image_size=224,
        task='mlc'
    )

    # Test input
    batch_size = 4
    x = torch.randn(batch_size, 3, 224, 224)

    # Test reconstruction mode
    print("\n1. Testing Reconstruction Mode:")
    model.train_reconstruction()
    reconstructed = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Reconstructed shape: {reconstructed.shape}")
    print(f"   Trainable parameters: {sum(p.numel() for p in model.get_trainable_parameters())}")

    # Test classification mode
    print("\n2. Testing Classification Mode:")
    model.train_classification()
    predictions = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Predictions shape: {predictions.shape}")
    print(f"   Trainable parameters: {sum(p.numel() for p in model.get_trainable_parameters())}")

    # Test encoder extraction
    print("\n3. Testing Feature Extraction:")
    features = model.encode(x)
    print(f"   Latent features shape: {features.shape}")

    # Test model for multi-class classification
    print("\n4. Testing Multi-Class Configuration:")
    model_mcc = ConvolutionalAutoencoder(
        n_classes=30,
        task='mcc'
    )
    predictions_mcc = model_mcc.classify(x)
    print(f"   MCC predictions shape: {predictions_mcc.shape}")

    print("\nAll tests passed successfully!")
