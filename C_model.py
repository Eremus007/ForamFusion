#!/usr/bin/env python

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as FUNC_OP # PyTorch's optional neural network operations


class ProjectionHead(nn.Module):
    """
    This component takes an encoder's feature output and converts it to the shared feature space.
    Ensuring that both the visual and molecular modalities eventually share the same dimensionality. 
    """
    def __init__(
        self,
        input_dim: int,                                 # Dimension size of the encoder output
        shared_dim: int = 256,                          # Dimension size of the shared feature space
        hidden_dim: int = 512,                          # Dimension size of the intermediate hidden layer of the projection head.
    ):
        super().__init__()                              # Initialize parent neural network module that the projection head inherits from.  
        self.layers = nn.Sequential(                    # Create sequence of neural network layers. 
            nn.Linear(input_dim, hidden_dim),           # nn.Linear is a fully connected layer
            nn.GELU(),                                  # Activation function that uses Gaussian smoothing instead of a hard cut-off for negative weights.
            nn.Linear(hidden_dim, shared_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor: # takes embeddings/features as input in form of a Tensor, then outputs a Tensor with different dimensions. 
        return FUNC_OP.normalize(self.layers(features), p=2, dim=-1) # Runs features through the projection head turning them into the desired dimension, then normalizing them since we care about their direction, their magnitude is inconsequential. 


class PairedAlignmentModel(nn.Module):
    """
    This Component is a model that learns to put the representation of an image and its corresponding DNA Sequence
    closer together in the shared embedding space.
    """
    def __init__(                                       # Constructor that initializes the inner components and values when the object is created.  
        self,
        image_encoder: nn.Module,
        dna_encoder: nn.Module,
        shared_dim: int = 256,
        projection_hidden_dim: int = 512,
        freeze_encoders: bool = True,                   # Do we want to train the model?
    ):
        super().__init__()                              # Initialize parent neural network module that the projection head inherits from and sets the variables initialized during the constructor to the ones from the parent. 
        self.image_encoder = image_encoder
        self.dna_encoder = dna_encoder
        self.freeze_encoders = freeze_encoders
        self.shared_dim = shared_dim        

        self.image_projection = ProjectionHead(         # Converts the visual embeddings into the shared dimension using the projection above.
            image_encoder.output_dim,
            shared_dim,
            projection_hidden_dim,
        )
        self.dna_projection = ProjectionHead(           # Converts the visual embeddings into the shared dimension using the projection above.
            dna_encoder.output_dim,
            shared_dim,
            projection_hidden_dim,
        )
        
        if freeze_encoders:                             # Freezes the encoder weights if the boolean is set to True
            self.image_encoder.requires_grad_(False)
            self.dna_encoder.requires_grad_(False)

    def train(self, mode: bool = True):                 # Overwrite PyTorch's normal training method with our own.
        super().train(mode)                             # Performs PyTorch's normal training behavior by inheriting it.
        if self.freeze_encoders:                        # Then force encoders into evaluation mode if the encoders are frozen. 
            self.image_encoder.eval()                   
            self.dna_encoder.eval()
        return self                                     # The training model returns the model itself allows for things like: model.train().to(device)

    def forward(
        self,
        images: torch.Tensor,                           # Image Tensor
        input_ids: torch.Tensor,                        # Tokenized DNA Sequences  
        attention_mask: torch.Tensor,                   # Tels the transformer which tokens are real and which are padding. 
    ) -> tuple[torch.Tensor, torch.Tensor]:             # The Method returns a tuple with two tensors, image_z and dna_z of shape [batch_size, shared_dim]
        if self.freeze_encoders:
            with torch.no_grad():
                image_features = self.image_encoder(images)                     
                dna_features = self.dna_encoder(input_ids, attention_mask)
        else:
            image_features = self.image_encoder(images)
            dna_features = self.dna_encoder(input_ids, attention_mask)

        image_z = self.image_projection(image_features) # transform the image representation into the shared space.
        dna_z = self.dna_projection(dna_features)       # transform the dna representation into the shared space.
        return image_z, dna_z


class FusionHead(nn.Module):
    """
    This module fuses image_z and dna_z pair embeddings into a single Tensor representation per sample.
    """
    def __init__(
        self,
        shared_dim: int = 256,                          # Dimension size of the shared feature space
        hidden_dim: int = 512,                          # Dimension size of the intermediate hidden layer of the projection head.
    ):
        super().__init__()                              # Initialize parent neural network module that the projection head inherits from.  
        self.layers = nn.Sequential(                    # Create sequence of neural network layers. 
            nn.Linear(2 * shared_dim, hidden_dim),      # Fully connected layer 
            nn.GELU(),                                  # Activation function that uses Gaussian smoothing instead of a hard cut-off for negative weights.
            nn.Dropout(0.2),                            # Set 20% of incoming data to zero, to prevent overfitting.
        )
        self.output_dim = hidden_dim

    def forward(self, image_z, dna_z) -> torch.Tensor:
        fused = self.layers(torch.cat([image_z, dna_z], dim=-1)) 
        return fused                                             # Return a fused representation of each sample. 


# class ClassificationHead(nn.Module):
#     """
#     Takes a fused representation and predicts possible species from labels, then returns the raw logits.
#     """
#     def __init__(
#         self,
#         num_species: int,                               # Dimension size of the encoder output
#         hidden_dim: int = 512,                          # Dimension size of the intermediate hidden layer of the projection head.
#     ):
#         super().__init__()                              # Initialize parent neural network module that the projection head inherits from.  
#         self.layers = nn.Sequential(                    # Create sequence of neural network layers. 
#             nn.Linear(hidden_dim, num_species)
#         )

#     def forward(self, fused: torch.Tensor):
#         species_logits = self.layers(fused) 
#         return species_logits                           # Return logits in shape [batch_size, num_species]


class DistanceHead(nn.Module):
    """
    Predict a distance between two specimen embeddings using Neural regression.
    """

    def __init__(self, fused_dim: int, hidden_dim: int = 512, modality: str = "multimodal"):
        super().__init__()

        if modality == "multimodal":
            self.layers = nn.Sequential(
                nn.Linear(2 * fused_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
                nn.Softplus(),
            )
        else:   
            self.layers = nn.Sequential(
                nn.Linear(fused_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1),
                nn.Softplus(),
            )

    def forward(self, fused_a: torch.Tensor, fused_b: torch.Tensor) -> torch.Tensor:
        pair_features = torch.cat((torch.abs(fused_a - fused_b), fused_a * fused_b), dim=-1)
        return self.layers(pair_features).squeeze(-1)


if __name__ == "__main__":
    print("This file holds the alignment and projection classes for the ForamFusion model, " \
    "please run either 'Run_alignment_train.py' for training or 'Run_evaluation.py' for evaluation of a previously trained model.")
