import torch
import torch.nn as nn
import torchvision.models as models


class AutoEncoder(nn.Module):
    def __init__(self, input_shape):
        super(AutoEncoder, self).__init__()
        self.input_shape = input_shape
        self.encoder = self._build_encoder(input_shape)
        self.decoder = self._build_decoder(input_shape)

    def _build_encoder(self, input_shape):
        # Dynamically build the encoder based on the input dimensions
        num_channels = input_shape[1]
        encoder = nn.Sequential(
            nn.Conv2d(num_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(512 * (input_shape[2] // 16) * (input_shape[3] // 16), 128)
        )
        return encoder

    def _build_decoder(self, input_shape):
        # Dynamically build the decoder based on the input dimensions
        num_channels = input_shape[1]
        decoder = nn.Sequential(
            nn.Linear(128, 512 * (input_shape[2] // 16) * (input_shape[3] // 16)),
            nn.ReLU(),
            nn.Unflatten(1, (512, input_shape[2] // 16, input_shape[3] // 16)),
            nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(64, num_channels, kernel_size=2, stride=2)
        )
        return decoder

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded


class DataMerger(nn.Module):
    def __init__(self, encoder, num_classes=128):
        super(DataMerger, self).__init__()
        self.encoder = encoder
        self.fc = nn.Linear(num_classes * 2, num_classes)  # Merge two feature vectors

    def forward(self, input_data):
        # Assume input_data is a list containing two tensors
        in_1 = input_data[0]
        in_2 = input_data[1]

        # Extract features
        feat_1, _ = self.encoder(in_1)
        feat_2, _ = self.encoder(in_2)

        # Merge features
        combined_features = torch.cat((feat_1, feat_2), dim=1)
        output = self.fc(combined_features)
        return output