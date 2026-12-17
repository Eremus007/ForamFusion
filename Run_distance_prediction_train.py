#!/usr/bin/env python

from __future__ import annotations

import torch
import argparse
import csv
import random
import time

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as FUNC_OP

from PIL import Image
from pathlib import Path
from collections import OrderedDict

from A_data import (
    make_loader,
    collect_records,
    make_fixed_pairs,
)
from B_encoders import (
    BarcodeBERTEncoder,
    ResNet50Encoder,
    normalize_dna_sequence,
)
from C_model import PairedAlignmentModel, FusionHead, DistanceHead
from D_loss import (
    symmetric_info_nce, 
    distance_prediction_loss, 
    align_sequences, 
    preprocess_sequences, 
    hamming_distance,
    jukes_cantor_distance, 
    kimura_distance
    )
from E_visualisation import show_curve


class DistanceCache:
    def __init__(self, max_entries: int = 20_000):
        self.max_entries = max_entries
        self.values = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, id_a, id_b, seq_a, seq_b) -> float | None:
        id_a, id_b = str(id_a), str(id_b)

        if id_a <= id_b:
            key = (id_a, id_b)
        else:
            key = (id_b, id_a)
            seq_a, seq_b = seq_b, seq_a

        if key in self.values:
            self.hits += 1
            self.values.move_to_end(key)
            return self.values[key]

        self.misses += 1
        distance = calculate_distance_for_pair(seq_a, seq_b)
        self.values[key] = distance

        if len(self.values) > self.max_entries:
            self.values.popitem(last=False)

        return distance
    

def make_species_to_ids(manifest_path) -> dict[str, int]:
    """
    Creates a dictionary to easily convert from IDS to species labels for when we need them.
    """
    with Path(manifest_path).open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        rows = list(csv.DictReader(file))

    species_names = {row["species"].strip() for row in rows}
    species_names.discard("")

    if not species_names:
        raise ValueError("No species labels found.")

    return {name: i for i, name in enumerate(sorted(species_names))}

def set_seed(seed: int):
    """
    Helper function to set random seed for reproducibility.
    """                                                                                    
    random.seed(seed)                                                                                       # Set Python's random number generator
    np.random.seed(seed)                                                                                    # Set Numpy's random number generator
    torch.manual_seed(seed)                                                                                 # Set PyTorch's random seed
    if torch.cuda.is_available():                                                                           # If we use CUDA...
        torch.cuda.manual_seed_all(seed)                                                                    # Set seed for CUDA random number generator as well. 


def build_model(dna_model_name: str, shared_dim: int, hidden_dim: int, modality: str):
    """
    Creates the model component objects and then returns them as a single torch dictionary object.
    """
    image_encoder = ResNet50Encoder(freeze_backbone=True)
    dna_encoder = BarcodeBERTEncoder(model_name=dna_model_name, train_backbone=False)

    alignment = PairedAlignmentModel(
        image_encoder=image_encoder,
        dna_encoder=dna_encoder,
        shared_dim=shared_dim,
        freeze_encoders=True,
    )

    fusion = FusionHead(
        shared_dim=shared_dim,
        hidden_dim=hidden_dim,
    )

    distance = DistanceHead(
        fused_dim=fusion.output_dim,
        hidden_dim=hidden_dim,
        modality=modality
    )

    return nn.ModuleDict({
        "alignment": alignment,
        "fusion": fusion,
        "distance": distance,
    })


def calculate_distance_for_pair(seq_a: str, seq_b: str, distance : str = "kimura") -> float | None:
    """
    Calculate one pair's distance, but return None if the pair is invalid.
    """
    aligned_a, aligned_b = align_sequences(seq_a, seq_b)
    cleaned_a, cleaned_b = preprocess_sequences(aligned_a, aligned_b)

    if distance == "kimura":
        try:
            return float(kimura_distance(cleaned_a, cleaned_b))
        except (ValueError, ZeroDivisionError): # IF the pair is saturated or has no comparable sites
            return None
    elif distance == "hamming":
        try:
            return float(hamming_distance(cleaned_a, cleaned_b))
        except (ValueError, ZeroDivisionError): # IF the pair is saturated or has no comparable sites
            return None
    elif distance == "jukes_cantor":
        try:
            return float(jukes_cantor_distance(cleaned_a, cleaned_b))
        except (ValueError, ZeroDivisionError): # IF the pair is saturated or has no comparable sites
            return None


def train_alignment_one_epoch(alignment, loader, optimizer, device, temperature):
    alignment.train()
    total_loss = 0.0
    steps = 0

    for images, input_ids, attention_mask, _labels, _sequences, _sample_ids in loader:
        if images.shape[0] < 2:
            continue

        images = images.to(device, non_blocking=True)
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)

        image_z, dna_z = alignment(images, input_ids, attention_mask)
        loss = symmetric_info_nce(image_z, dna_z, temperature=temperature)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        steps += 1

    if steps == 0:
        raise ValueError("No training batches had at least two specimens.")

    return total_loss / steps                                                                        # Return average loss over all batches. 


def train_distance_one_epoch(model, train_loader, optimizer, device, distance_cache, modality, freeze_alignment=True):
    """one complete pass through the training dataset.."""
    model.train()

    if freeze_alignment:
        model["alignment"].eval()

    total_loss = 0.0
    total_abs_error = 0.0
    total_squared_error = 0.0
    total_pairs = 0

    for images, input_ids, attention_mask, _labels, sequences, sample_ids in train_loader:
        batch_size = len(sequences)
        if batch_size < 2:
            continue

        images = images.to(device, non_blocking=True)
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)

        query_ids = torch.arange(batch_size, device=device)                                     # Select one random target from this batch for each query .
        offset = torch.randint(batch_size - 1, (batch_size,), device=device)
        target_ids = offset + (offset >= query_ids).long()                                      # ensuring the target pair is not the same entry as the query pair

        image_z, dna_z = model["alignment"](images, input_ids, attention_mask)                  # Run model and encode each specimen once.
        fused = model["fusion"](image_z, dna_z)

        valid_queries = [] 
        valid_targets = [] 
        target_values = []

        for i, j in enumerate(target_ids.cpu().tolist()):                                       # Calculate/store or retrieve one sequence-distance target per sampled pair.
            calculated_distance = distance_cache.get(
                sample_ids[i], 
                sample_ids[j],
                sequences[i], 
                sequences[j],
                )
            
            if calculated_distance is not None:
                valid_queries.append(i)
                valid_targets.append(j)
                target_values.append(calculated_distance)
                                        
        if not target_values:
            continue

        query_ids = torch.tensor(valid_queries, device=device)
        target_ids = torch.tensor(valid_targets, device=device)

        # print("image_z:", image_z.shape)
        # print("dna_z:", dna_z.shape)
        # print("fused:", fused.shape)
        # print("query:", fused[query_ids].shape)
        # print("target:", fused[target_ids].shape)

        if modality == "dna":
            predicted_distances = model["distance"](dna_z[query_ids], dna_z[target_ids])
            # print("Selected: DNA-Only") 
        elif modality == "image":
            predicted_distances = model["distance"](image_z[query_ids], image_z[target_ids]) 
            # print("Selected: Image-Only")
        else:                                                                                       # In any other case, do multimodal
            predicted_distances = model["distance"](fused[query_ids], fused[target_ids]) 

        distance_targets = torch.tensor(
            target_values,
            dtype=predicted_distances.dtype,
            device=device,
        )

        loss = distance_prediction_loss(predicted_distances, distance_targets)
        errors = predicted_distances.detach() - distance_targets
        total_abs_error += errors.abs().sum().item()
        total_squared_error += errors.square().sum().item()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        number_of_pairs = len(target_values)
        total_loss += loss.item() * number_of_pairs
        total_pairs += number_of_pairs

        average_epoch_loss = total_loss / total_pairs
        mae = total_abs_error / total_pairs
        mse = total_squared_error / total_pairs
        rmse = mse ** 0.5

    if total_pairs == 0:
        raise ValueError("No valid distance pairs were found.")
    
    return average_epoch_loss, mae, mse, rmse   


@torch.no_grad()
def validate_epoch(model, loader, fixed_pairs, device, modality, pair_batch_size=1024):
    model.eval()
    embeddings = {}

    for images, input_ids, attention_mask, _labels, _sequences, sample_ids in loader:
        images = images.to(device, non_blocking=True)
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)

        image_z, dna_z = model["alignment"](
            images, input_ids, attention_mask
        )

        if modality == "dna":
            selected = dna_z
        elif modality == "image":
            selected = image_z
        else:
            selected = model["fusion"](image_z, dna_z)

        for sample_id, embedding in zip(sample_ids, selected):
            embeddings[str(sample_id)] = embedding.detach().cpu()

    abs_error_sum = 0.0
    squared_error_sum = 0.0
    n_pairs = 0

    for start in range(0, len(fixed_pairs), pair_batch_size):
        chunk = fixed_pairs[start:start + pair_batch_size]
        ids_a, ids_b, targets = zip(*chunk)

        missing = [
            sid for sid in (*ids_a, *ids_b)
            if sid not in embeddings
        ]
        if missing:
            raise KeyError(f"Pair IDs missing from loader: {missing[:5]}")

        a = torch.stack([embeddings[sid] for sid in ids_a]).to(device)
        b = torch.stack([embeddings[sid] for sid in ids_b]).to(device)
        y = torch.tensor(targets, dtype=a.dtype, device=device)

        prediction = model["distance"](a, b).reshape(-1)
        if prediction.shape != y.shape:
            raise ValueError(
                f"Prediction shape {prediction.shape} != target shape {y.shape}"
            )

        errors = prediction - y
        abs_error_sum += errors.abs().sum().item()
        squared_error_sum += errors.square().sum().item()
        n_pairs += len(chunk)

    if n_pairs == 0:
        raise ValueError("No validation pairs were evaluated.")

    mae = abs_error_sum / n_pairs
    rmse = (squared_error_sum / n_pairs) ** 0.5

    return mae, rmse

def sync_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def main():
    # python Run_distance_prediction_train.py --data-source bioscan --modality multimodal --output bioscan_multimodal.pt
    # python Run_distance_prediction_train.py --data-source manifest --train-csv ./data/train_manifest.csv --val-csv ./data/val_manifest.csv --modality multimodal --output manifest_multimodal.pt --validation-pairs 500

    parser = argparse.ArgumentParser()                                                                      # Arguments coming from the command line.
    """Dataset specifications"""
    parser.add_argument("--data-source", choices=["manifest", "bioscan"], default="bioscan")
    
    parser.add_argument("--train-csv", default=None)
    parser.add_argument("--val-csv", default=None)

    parser.add_argument("--bioscan-root", type=str, default="~/Datasets/bioscan/")
    parser.add_argument("--bioscan-training-split", type=str, default="train") # train, val, test
    parser.add_argument("--bioscan-validation-split", type=str, default="val") # train, val, test
    parser.add_argument("--validation-pairs", type=int, default=20000)

    parser.add_argument("--output", default="distance.pt")

    """Training Parameters"""
    parser.add_argument("--modality", type=str, choices=["dna", "image", "multimodal"], default="multimodal")   
    parser.add_argument("--patience", type=int, default=5)     
    parser.add_argument("--min-delta", type=float, default=0.0)          
    parser.add_argument("--max-epochs", type=int, default=30)               
    parser.add_argument("--shared-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--align-learning-rate", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--cache-size", type=int, default=20000)
    parser.add_argument("--dna-model", default="bioscan-ml/BarcodeBERT")

    """Optional Reproducibility"""
    parser.add_argument("--train-alignment", action=argparse.BooleanOptionalAction, default=False)           # specify "--no-train-alignment" to not train alignment
    parser.add_argument("--alignment-epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42069)

    args = parser.parse_args()                                                                              # Creates an object containing all the command line arguments. 

    set_seed(args.seed)                                                                                     # Call the helper function to set the random seed. 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")                                   # Use Cuda if GPU is available, otherwise use the CPU.

    if args.modality == "dna":
        print("Selected: DNA-Only") 
    elif args.modality == "image":
        print("Selected: Image-Only")
    else:                                                                                      
        print("Selected: Multi-Modal")

    if args.data_source == "manifest":
        species_to_ids = make_species_to_ids(args.train_csv)
    else:
        species_to_ids = {}

    print("Building Model components...")
    model = build_model(                                                                                    # Creates the model components.
        dna_model_name=args.dna_model,
        shared_dim=args.shared_dim,
        hidden_dim=args.hidden_dim,
        modality=args.modality,
    ).to(device) 

    print("Creating training dataset loader...")
    train_loader = make_loader(           
        model=model,
        batch_size=args.batch_size,                                                                     
        shuffle=True,
        data_source=args.data_source,
        manifest_path=args.train_csv,
        species_to_ids=species_to_ids or {},
        num_workers=args.num_workers,
        bioscan_root=args.bioscan_root,
        split=args.bioscan_training_split,
        download=True,
    )

    print("Creating validation dataset loader...")
    validation_loader = make_loader(           
            model=model,                                                                    
            batch_size=args.batch_size,
            shuffle=False,
            data_source=args.data_source,
            manifest_path=args.val_csv,
            species_to_ids=species_to_ids or {},
            num_workers=args.num_workers,
            bioscan_root=args.bioscan_root,
            split=args.bioscan_validation_split,
            download=True,
        )

    alignment_training_losses = []  
    distance_training_losses = []                                                                                    # Create empty lists to store training values per epoch                                                                              
    sync_cuda(device)
    run_time_start= time.perf_counter()

    if args.train_alignment:
        print("Training Alignment Model...")
        alignment = model["alignment"]
        alignment_optimizer = torch.optim.AdamW(
            (p for p in alignment.parameters() if p.requires_grad), lr=args.align_learning_rate)

        for epoch in range(1, args.alignment_epochs + 1):
            loss = train_alignment_one_epoch(
                alignment,
                train_loader,
                alignment_optimizer,
                device,
                temperature=args.temperature,
            )
            alignment_training_losses.append(loss)
            print(f"epoch={epoch:03d} train_loss={loss:.5f}") 

        model["alignment"].requires_grad_(False)                                                            # Freeze the pretrained alignment features for distance training.
        freeze_alignment = True

        distance_parameters = (
            list(model["fusion"].parameters())
            + list(model["distance"].parameters())
        )
    else:
        freeze_alignment = False
        distance_parameters = [p for p in model.parameters() if p.requires_grad]                          # Train alignment, fusion, and distance model together.

    print("Collecting Records...")
    val_records = collect_records(validation_loader)
    validation_distance_cache = DistanceCache(
        max_entries=max(args.validation_pairs, 1)
    )

    print("Creating Fixed validation pairs...")
    fixed_val_pairs = make_fixed_pairs(
        val_records,
        args.validation_pairs,
        validation_distance_cache,
        seed=args.seed + 1,
    )
    print(f"Using {len(fixed_val_pairs)} fixed validation pairs")
    
    print("Training Distance Model...")
    distance_optimizer = torch.optim.AdamW(distance_parameters, lr=args.align_learning_rate)
    target_distance_cache = DistanceCache(max_entries=args.cache_size)

    best_val_mae = float("inf")
    best_state = None
    bad_epochs = 0
    all_metrics = []

    for epoch in range(1, args.max_epochs + 1):                                                                 # Distance prediction Training loop
        sync_cuda(device)
        epoch_time_start = time.perf_counter()
        train_loss, train_mae, train_mse, train_rmse = train_distance_one_epoch(
            model,
            train_loader,
            distance_optimizer,
            device,
            target_distance_cache,
            args.modality,
            freeze_alignment,
        )
        distance_training_losses.append(train_loss)
        # print(f"epoch={epoch:03d} train_loss={train_loss:.5f} mean_absolute_error={train_mae:.5f} mean_squared_error={train_mse:.5f} Root_mean_squared_error={train_rmse:.5f}")

        val_mae, val_rmse = validate_epoch(
            model,
            validation_loader,
            fixed_val_pairs,
            device,
            args.modality,
        )

        improved = val_mae < best_val_mae - args.min_delta
        if improved:
            best_val_mae = val_mae
            bad_epochs = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_epoch = epoch
        else:
            bad_epochs += 1

        sync_cuda(device)
        epoch_time_seconds = time.perf_counter() - epoch_time_start

        all_metrics.append([epoch, train_loss, train_mae, train_rmse, val_mae, val_rmse, epoch_time_seconds, "prediction"])
        
        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_loss:.5f} "
            f"train_mae={train_mae:.5f} "
            f"train_rmse={train_rmse:.5f} "
            f"val_mae={val_mae:.5f} "
            f"val_rmse={val_rmse:.5f} "
            f"training_time={epoch_time_seconds:.1f} "
            f"patience={bad_epochs}/{args.patience} "
        )
        
        if bad_epochs >= args.patience:
            print(f"Early stopping; best validation MAE={best_val_mae:.5f} at epoch {best_epoch:03d}")
            break

    metrics_dataframe = pd.DataFrame(all_metrics, columns=["epoch", "train_loss", "train_mae", "train_rmse", "val_mae", "val_rmse", "training_time", "training_step"])
    # print(metrics_dataframe)

    if best_state is None:
        raise RuntimeError("No validation checkpoint was recorded.")

    model.load_state_dict(best_state)

    # Save Model and training metrics =====================================================================
    output_folder = Path("./outputs/")
    output_folder.mkdir(parents=True, exist_ok=True)

    output_path = output_folder / Path(args.output).name
    log_output_path = output_path.with_suffix(".csv")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_output_path.parent.mkdir(parents=True, exist_ok=True)
                
    metrics_dataframe.to_csv(log_output_path, index=False, sep=",", encoding="utf-8", float_format="%.5f")
    torch.save(                                                                                             # Create PyTorch checkpoint
        {
            "model_weights":  model.state_dict(),
            "dna_model_name": args.dna_model,
            "shared_dim": args.shared_dim,
            "hidden_dim": args.hidden_dim,
            "species_mapping": species_to_ids,
        },
        output_path,
    )
    print(f"Saved metrics to: {log_output_path.resolve()}")
    print(f"Saved model to: {output_path.resolve()}")

    sync_cuda(device)
    final_run_time = time.perf_counter() - run_time_start
    print(f"Final Run time: {final_run_time:.3f} seconds")
    show_curve(metrics_dataframe["train_loss"])

if __name__ == "__main__":
    main()
   