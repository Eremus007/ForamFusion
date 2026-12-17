#!/usr/bin/env python

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as FUNC_OP
import pandas as pd

from A_data import make_loader, BIOSCANDataset, PairedSpecimenDataset, make_fixed_pairs, collect_records
from Run_distance_prediction_train import build_model, set_seed, DistanceCache
from D_loss import (
    symmetric_info_nce, 
    distance_prediction_loss, 
    align_sequences, 
    preprocess_sequences, 
    calculate_transitions_and_transversions, 
    hamming_distance,
    jukes_cantor_distance, 
    kimura_distance
    )
from E_visualisation import show_umap_features

@torch.no_grad()
def evaluate_model(model, loader, fixed_pairs, device, modality, pair_batch_size=1024):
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
        elif modality == "multimodal":
            selected = model["fusion"](image_z, dna_z)
        else:
            raise ValueError(f"Unknown modality: {modality}")

        for sample_id, embedding in zip(sample_ids, selected):
            embeddings[str(sample_id)] = embedding.detach().cpu()

    loss_sum = 0.0
    abs_error_sum = 0.0
    squared_error_sum = 0.0
    n_pairs = 0
    all_predictions = []
    all_targets = []
    pair_ids = []

    for start in range(0, len(fixed_pairs), pair_batch_size):
        chunk = fixed_pairs[start:start + pair_batch_size]
        query_ids, target_ids, distance_targets = zip(*chunk)
        query_ids = [str(sample_id) for sample_id in query_ids]
        target_ids = [str(sample_id) for sample_id in target_ids]

        missing = [
            sample_id for sample_id in (*query_ids, *target_ids)
            if sample_id not in embeddings
        ]
        if missing:
            raise KeyError(f"Pair IDs missing from loader: {missing[:5]}")

        query_z = torch.stack([embeddings[sample_id] for sample_id in query_ids]).to(device)
        target_z = torch.stack([embeddings[sample_id] for sample_id in target_ids]).to(device)
        distance_targets = torch.tensor(distance_targets, dtype=query_z.dtype, device=device)

        predicted_distances = model["distance"](query_z, target_z).reshape(-1)
        if predicted_distances.shape != distance_targets.shape:
            raise ValueError(f"Prediction shape {predicted_distances.shape} != target shape {distance_targets.shape}")

        loss = distance_prediction_loss(
                predicted_distances,
                distance_targets,
            )

        errors = predicted_distances - distance_targets
        abs_error_sum += errors.abs().sum().item()
        squared_error_sum += errors.square().sum().item()
        n_pairs += len(chunk)

        loss_sum += loss.item() * len(chunk)
        all_predictions.append(predicted_distances.cpu())
        all_targets.append(distance_targets.cpu())
        pair_ids.extend(zip(query_ids, target_ids))

    if n_pairs == 0:
        raise ValueError("No validation pairs were evaluated.")

    mae = abs_error_sum / n_pairs
    mse = squared_error_sum / n_pairs
    rmse = mse ** 0.5
    total_loss = loss_sum / n_pairs

    predictions = torch.cat(all_predictions)
    targets = torch.cat(all_targets)
    metrics = {
        "loss": total_loss,
        "mean_absolute_error": mae,
        "mean_squared_error": mse,
        "root_mean_squared_error": rmse,
    }

    return pair_ids, targets, predictions, metrics


@torch.inference_mode()
def extract_embeddings(model, loader, device):
    model.eval()

    image_parts = []
    dna_parts = []
    fused_parts = []
    label_parts = []
    sample_ids = []

    for images, input_ids, attention_mask, labels, _sequences, ids in loader:
        images = images.to(device, non_blocking=True)
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)

        image_z, dna_z = model["alignment"](
            images, input_ids, attention_mask
        )
        fused_z = model["fusion"](image_z, dna_z)

        image_parts.append(image_z.cpu())
        dna_parts.append(dna_z.cpu())
        fused_parts.append(fused_z.cpu())
        label_parts.append(labels.cpu())
        sample_ids.extend(list(ids))

    return {
        "sample_ids": sample_ids,
        "labels": torch.cat(label_parts),
        "image_embeddings": torch.cat(image_parts),
        "dna_embeddings": torch.cat(dna_parts),
        "fused_embeddings": torch.cat(fused_parts),
    }

def main():
    # python Run_distance_evaluation.py --data-source manifest --evaluation-csv ./data/val_manifest.csv --visualize
    # python Run_distance_evaluation.py --data-source bioscan --visualize
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-source", choices=["manifest", "bioscan"], default="bioscan")
    parser.add_argument("--evaluation-csv", default=None)
    parser.add_argument("--bioscan-root", type=str, default="~/Datasets/bioscan/")
    parser.add_argument("--bioscan-split", type=str, default="test") # train, val, test
    # parser.add_argument("--validation-pairs", type=int, default=20000)
    parser.add_argument("--output", default="evaluation_metrics.csv")
    parser.add_argument("--output-root-dir", default="./outputs/")
    parser.add_argument("--seed", type=int, default=42069)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-predictions", default=None)
    parser.add_argument("--visualize", action="store_true")
    
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed) 

    model_specs = [
        ("bioscan_dna_only_no_alignment.pt", "dna"),
        ("bioscan_image_only_no_alignment.pt", "image"),
        ("bioscan_multimodal_no_alignment.pt", "multimodal"),
        ("bioscan_dna_only_with_alignment.pt", "dna"),
        ("bioscan_image_only_with_alignment.pt", "image"),
        ("bioscan_multimodal_with_alignment.pt", "multimodal"),
    ]

    checkpoint_dir = Path(args.output_root_dir)
    first_filename, first_modality = model_specs[0]
    first_checkpoint = torch.load(
        checkpoint_dir / first_filename,
        map_location="cpu",
        weights_only=True,
    )

    species_to_ids = first_checkpoint.get("species_mapping", {})

    temp_model = build_model(
        dna_model_name=first_checkpoint["dna_model_name"],
        shared_dim=first_checkpoint["shared_dim"],
        hidden_dim=first_checkpoint["hidden_dim"],
        modality=first_modality,
    )
    
    loader =  make_loader(           
        model=temp_model,
        batch_size=args.batch_size,                                                                     
        shuffle=False,
        data_source=args.data_source,
        manifest_path=args.evaluation_csv,
        species_to_ids=species_to_ids or {},
        num_workers=args.num_workers,
        bioscan_root=args.bioscan_root,
        split=args.bioscan_split,
        download=True,
    )
    
    print("Collecting Records...")
    records = collect_records(loader)
    requested_pairs  = len(records)
    distance_cache = DistanceCache(max_entries=max(requested_pairs , 1))
    
    print("Creating Fixed validation pairs...")
    fixed_pairs = make_fixed_pairs(
        records,
        requested_pairs,
        distance_cache,
        seed=args.seed + 1,
    )
    print(f"Requested {requested_pairs}; generated {len(fixed_pairs)} fixed pairs")

    all_metrics = []

    for filename, modality in model_specs:
        checkpoint_path = Path(args.output_root_dir)/ filename
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        model = build_model(
            dna_model_name=checkpoint["dna_model_name"],
            shared_dim=checkpoint["shared_dim"],
            hidden_dim=checkpoint["hidden_dim"],
            modality=modality,
        ).to(device)
        
        model.load_state_dict(checkpoint["model_weights"])
        model.eval()

        if args.visualize:
            embeddings = extract_embeddings(model, loader, device)
            show_umap_features({"DNA": embeddings["dna_embeddings"], "Image": embeddings["image_embeddings"]}, embeddings["labels"], f"./{args.output_root_dir}/{checkpoint_path.stem}_shared_Feature Space", f"{checkpoint_path.stem}: Shared Feature Space")
            if modality == "multimodal":
                show_umap_features({"FUSED": embeddings["fused_embeddings"]}, embeddings["labels"], f"./{args.output_root_dir}/{checkpoint_path.stem}_fused_distance_vectorspace", f"{checkpoint_path.stem}: Fused distance vectorspace")

        pair_ids, targets, predicted_distances, metrics = evaluate_model(
                model,
                loader,
                fixed_pairs,
                device,
                modality,
            )

        all_metrics.append([
            checkpoint_path.stem,
            modality,
            len(pair_ids),
            metrics["loss"], 
            metrics["mean_absolute_error"], 
            metrics["root_mean_squared_error"], 
            metrics["mean_squared_error"],
            ])

        print(f"Evaluated {len(pair_ids)} pairs")
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        if args.save_predictions:
            prediction_dir = Path(args.save_predictions)
            prediction_dir.mkdir(parents=True, exist_ok=True)
            output_path = prediction_dir / f"{checkpoint_path.stem}_predictions.pt"

            torch.save(
                {   
                    "fixed_pairs": fixed_pairs,
                    "pair_ids": pair_ids,
                    "targets": targets,
                    "predicted_distances": predicted_distances,
                    "metrics": metrics,
                    "species_mapping": species_to_ids,
                },
                output_path,
            )
            print(f"Saved predictions to {output_path.resolve()}")

    metrics_dataframe = pd.DataFrame(all_metrics, columns=[
        "model",
        "modality",
        "num_pairs", 
        "evaluation_loss", 
        "evaluation_mae", 
        "evaluation_rmse", 
        "evaluation_mse"],
        )    

    # Save Model and training metrics =====================================================================
    output_folder = Path(args.output_root_dir)
    output_folder.mkdir(parents=True, exist_ok=True)

    output_path = output_folder / Path(args.output).name
    log_output_path = output_path.with_suffix(".csv")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_output_path.parent.mkdir(parents=True, exist_ok=True)
                
    metrics_dataframe.to_csv(log_output_path, index=False, sep=",", encoding="utf-8", float_format="%.5f")
    print(f"Saved metrics to: {log_output_path.resolve()}")

if __name__ == "__main__":
    main()
