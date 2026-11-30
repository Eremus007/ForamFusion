#!/usr/bin/env python
from pathlib import Path
import shutil
import csv
import random
import itertools
from collections import defaultdict
from bioscan_dataset import BIOSCAN5M
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from PIL import Image
from torch.utils.data import DataLoader, Dataset

import torch
import torch.nn as nn


class BIOSCANDataset(Dataset):
    def __init__(self, root, split, image_transform, dna_tokenizer, species_to_ids=None,
                 download=True):
        self.base = BIOSCAN5M(
            root=str(root),
            split=split,
            modality=("image", "dna"),
            image_package="cropped_256",
            max_nucleotides=660,
            target_type="species",
            target_format="text",
            output_format="dict",
            transform=image_transform,
            download=download,
        )
        self.species_to_ids = species_to_ids or {}
        self.dna_tokenizer = dna_tokenizer 

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = self.base[index]
        species = sample.get("species")
        species = species.strip() if isinstance(species, str) else ""

        label = self.species_to_ids.get(species, -1)
        sample_id = str(self.base.metadata.iloc[index]["processid"])

        sequence = normalize_dna_sequence(sample["dna"])                                               # Takes the barcode sequence from the csv and runs it through the normalization function. 
        if not sequence:
            raise ValueError(f"Empty DNA sequence for sample {sample_id}")                            # Checks whether the sequence is empty after preprocessing. 
        encoded = self.dna_tokenizer(                                                                       # Passes the sequence into the BarcodeBERT tokenizer.
            sequence,
            padding=True,                                                                                   # Padding happens later in the collator
            return_tensors="pt",
        )
        input_ids = torch.as_tensor(encoded["input_ids"]).reshape(-1).long()                                # Returns the token IDs after flattening it to a single list in 64-bit integer tensor format. 
        attention_mask = torch.as_tensor(encoded["attention_mask"]).reshape(-1).long()                      # Does something similar for the attention mask as above.

        return sample["image"], input_ids, attention_mask, label, sequence, sample_id


class PairedSpecimenDataset(Dataset):
    """Takes Manifest CSV and turns it into paired training examples."""
    """One CSV row per specimen with a matched image and DNA sequence."""

    CHECK_IF_EXIST = {"processid", "sampleid", "species", "dna_barcode"}

    def __init__(self, manifest_path: str | Path, image_transform, dna_tokenizer, species_to_ids: dict[str, int]):
        self.manifest_path = Path(manifest_path).resolve()                                                  # Resolve CSV path into an absolute path.
        with self.manifest_path.open("r", newline="", encoding="utf-8-sig") as file:                           # Open/Read CSV
            reader = csv.DictReader(file)                                                                      # Turns each row of the CSV into a python dictionary.
            missing = self.CHECK_IF_EXIST - set(reader.fieldnames or [])                                   # Check missing columns.
            if missing:
                raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
            self.rows = list(reader)

        if not self.rows:
            raise ValueError(f"No samples found in {self.manifest_path}")

        sample_ids = [row["sampleid"] for row in self.rows]                                                # Creates a list of sample IDs
        if len(set(sample_ids)) != len(sample_ids):                                                         # Check for and remove duplicates
            raise ValueError(
                "Ensure one row per unique sample_id"
            )

        self.image_transform = image_transform                                                              # Stores the image preprocessing function in the dataset object.
        self.dna_tokenizer = dna_tokenizer                                                                  # Stores the BarcodeBERT tokenizer in the dataset object.
        self.species_to_ids = species_to_ids

    def __len__(self):
        return len(self.rows)                                                                               # Returns the number of CSV rows and thus the amount of sample pairs. 

    def __getitem__(self, index):                                                                           # Given an index, how do I retrieve one sample example?
        row = self.rows[index]  
        image_path = Path("./images/"+ row["processid"] + ".jpg")
        if not image_path.is_absolute():
            image_path = self.manifest_path.parent / image_path                                             # Turn absolute paths relative.

        with Image.open(image_path) as image:                                                               # Open the image using Pillow.
            image = self.image_transform(image.convert("RGB"))                                              # Ensure the image has three color channels then does the preprocessing for the image encoder.

        sequence = normalize_dna_sequence(row["dna_barcode"])                                               # Takes the barcode sequence from the csv and runs it through the normalization function. 
        if not sequence:
            raise ValueError(f"Empty DNA sequence for sample {row['sampleid']}")                            # Checks whether the sequence is empty after preprocessing. 
        encoded = self.dna_tokenizer(                                                                       # Passes the sequence into the BarcodeBERT tokenizer.
            sequence,
            padding=True,                                                                                   # Padding happens later in the collator
            return_tensors="pt",
        )

        input_ids = torch.as_tensor(encoded["input_ids"]).reshape(-1).long()                                # Returns the token IDs after flattening it to a single list in 64-bit integer tensor format. 
        attention_mask = torch.as_tensor(encoded["attention_mask"]).reshape(-1).long()                      # Does something similar for the attention mask as above.
        species = row["species"].strip()
        label = torch.tensor(self.species_to_ids.get(species, -1), dtype=torch.long)

        # if index < 5:  
        #     print(row["sampleid"] , tuple(input_ids.shape), tuple(attention_mask.shape))

        return image, input_ids, attention_mask, label, sequence, row["sampleid"]                                     # Returns everything needed from the requested sample. 


# class PairedCollator:
#     def __init__(self, tokenizer):
#         self.pad_id = tokenizer.pad_token_id
#         if self.pad_id is None:
#             self.pad_id = tokenizer.convert_tokens_to_ids("[UNK]")
#         if isinstance(self.pad_id, (list, tuple)):
#             if len(self.pad_id) != 1:
#                 raise ValueError(f"Expected one padding ID, got {self.pad_id!r}")
#             self.pad_id = self.pad_id[0]

#     def __call__(self, samples):
#         images, ids, masks, labels, sequences, sample_ids = zip(*samples)

#         input_ids = pad_sequence(
#             [torch.as_tensor(x).reshape(-1).long() for x in ids],
#             batch_first=True,
#             padding_value=self.pad_id,
#         )
#         attention_mask = pad_sequence(
#             [torch.as_tensor(x).reshape(-1).long() for x in masks],
#             batch_first=True,
#             padding_value=0,
#         )

#         labels = torch.tensor(
#             [int(torch.as_tensor(label).item()) for label in labels],
#             dtype=torch.long,
#         )

#         return (
#             torch.stack(images),
#             input_ids,
#             attention_mask,
#             labels,
#             list(sequences),
#             list(sample_ids),
#         )
    
def make_loader(
    model,
    batch_size,
    shuffle,
    data_source="manifest",
    manifest_path=None,
    bioscan_root=None,
    split=None,
    species_to_ids=None,
    num_workers=0,
    download=False,
):
    alignment = model["alignment"]
    image_transform = alignment.image_encoder.preprocess
    tokenizer = alignment.dna_encoder.tokenizer

    if data_source == "manifest":
        if manifest_path is None:
            raise ValueError("manifest_path is required for data_source='manifest'")
        dataset = PairedSpecimenDataset(
            manifest_path,
            image_transform,
            dna_tokenizer=tokenizer,
            species_to_ids=species_to_ids,
        )
    elif data_source == "bioscan":
        if bioscan_root is None or split is None:
            raise ValueError("bioscan_root and split are required for BIOSCAN")
        dataset = BIOSCANDataset(
            bioscan_root,
            split,
            image_transform,
            dna_tokenizer=tokenizer,
            species_to_ids=species_to_ids,
            download=download,
        )
    else:
        raise ValueError(f"Please specify a data source [alignment/bioscan] you entered: {data_source}")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        # collate_fn=PairedCollator(tokenizer),
    )


def normalize_dna_sequence(sequence: str) -> str:
    """Normalize a sequence body; do not pass FASTA headers."""
    sequence = "".join(sequence.split()).upper().replace("U", "T")                      # remove empty space, ensure all characters are uppercase and ensure input RNA sequences are read as DNA. 
    # Keep the input alphabet compatible with BarcodeBERT.
    return "".join(base if base in "ACGT" else "N" for base in sequence)            


def collect_records(loader):
    records = []
    seen_ids = set()

    for _images, _input_ids, _mask, _labels, sequences, sample_ids in loader:
        for sample_id, sequence in zip(sample_ids, sequences):
            sample_id = str(sample_id)
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate sample_id in split: {sample_id}")
            seen_ids.add(sample_id)
            records.append({"sample_id": sample_id, "sequence": sequence})

    return records


def make_fixed_pairs(records, requested_pairs, distance_cache, seed):
    n = len(records)
    total_possible = n * (n - 1) // 2

    if total_possible == 0:
        raise ValueError("Need at least two specimens to make pairs.")
    if requested_pairs < 1:
        raise ValueError("--validation-pairs must be positive.")

    requested_pairs = min(requested_pairs, total_possible)
    pairs = []

    def add_pair(i, j):
        a, b = records[i], records[j]
        target = distance_cache.get(
            a["sample_id"], b["sample_id"],
            a["sequence"], b["sequence"],
        )
        if target is not None:
            pairs.append((a["sample_id"], b["sample_id"], float(target)))

    if requested_pairs == total_possible:
        # Exact evaluation for a small split.
        for i, j in itertools.combinations(range(n), 2):
            add_pair(i, j)
    else:
        # Fixed reproducible sample across the full split.
        rng = random.Random(seed)
        seen = set()
        attempts = 0
        max_attempts = max(1_000, 100 * requested_pairs)

        while len(pairs) < requested_pairs and attempts < max_attempts:
            i, j = sorted(rng.sample(range(n), 2))
            attempts += 1

            if (i, j) in seen:
                continue
            seen.add((i, j))
            add_pair(i, j)

    if not pairs:
        raise ValueError("No valid pair distances were found.")

    if len(pairs) < requested_pairs:
        print(
            f"Warning: requested {requested_pairs} valid pairs, "
            f"but found {len(pairs)}."
        )

    return pairs


# ------------------------------------------------------------------------------- Functions below are used for creating custom manifest and are not used inside the architecture. 

def get_sequences(file="./csv/BIOSCAN_5M_Insect_Dataset_metadata.csv"):
    with open(file, 'r') as inputfile:
        line = inputfile.readline()
        while len(line) != 0:
            print(line[11], "\n")
            line = inputfile.readline().split(',')
        inputfile.close()


def get_line(file="./csv/BIOSCAN_5M_Insect_Dataset_metadata.csv"):
    with open(file, 'r') as inputfile:
        line = inputfile.readline()
        print(line)
        while len(line) != 0:
            # print(line, "\n")
            line = inputfile.readline().split(',')
        inputfile.close()


def write_to_file(output_path, line, overwrite=True):
     if overwrite:
          open(output_path, 'w').close()
     with open(output_path, "a") as outputfile:
          outputfile.write(line)


def convert_BIOSCAN_metadata(file="./csv/BIOSCAN_5M_Insect_Dataset_metadata.csv", output_path="./data/manifest.csv", num_pairs=10):
    counter = 0
    with open(file, 'r') as inputfile:
        line = inputfile.readline().split(',')
        write_to_file(output_path, ','.join([line[0], line[1], line[9], line[11]]) + '\n')
        print(f"Saved headerfile to {output_path}")
        while len(line) != 0:
        # for i in range (0, 100):
            line = inputfile.readline().split(',')
            # print(','.join((line[1], (line[8], line[9]), line[11])), '\n')
            if len(line[9]) != 0:
                counter += 1
                write_to_file(output_path, ','.join([line[0], line[1], line[9], line[11]]) + '\n', False)
            if counter == num_pairs:
                break
        inputfile.close()


def find_image(directory, filename, filetype=".jpg"):
    image_paths = list(directory.rglob(filename+filetype))
    return image_paths


def copy_image_to_directory(original_directory, target_directory):
    source_path = Path(original_directory)
    target_directory = Path(target_directory)
    target_directory.mkdir(parents=True, exist_ok=True)

    filename = original_directory.name
    target_path = target_directory / filename

    shutil.copy2(original_directory, target_path)


def prepare_manifest(images_directory, manifest_file="./data/manifest.csv"):
    with open(manifest_file, 'r') as inputfile:
            line = inputfile.readline()
            while len(line) != 0:
                processid = line[0]
                paths = find_image(images_directory,  processid)
                for path in paths:
                    copy_image_to_directory(path, "./data/images")
                
                line = inputfile.readline().split(',')
            inputfile.close()


def split_manifest(
    input_path,
    train_path,
    val_path,
    val_fraction=0.30,
    seed=42,
):
    input_path = Path(input_path)

    with input_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        required = {"sampleid", "species", "dna_barcode"}

        missing = required - set(fieldnames)
        if missing:
            raise ValueError(f"Manifest is missing columns: {sorted(missing)}")

        rows = list(reader)

    # Keep complete examples that this image-plus-DNA classifier can use.
    rows = [
        row for row in rows
        if row["species"].strip() and row["dna_barcode"].strip()
    ]

    sample_ids = [row["sampleid"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Manifest has duplicate sample IDs.")

    groups = defaultdict(list)
    for row in rows:
        groups[row["species"].strip()].append(row)

    rng = random.Random(seed)
    train_rows = []
    val_rows = []
    singleton_species = 0

    for species_rows in groups.values():
        rng.shuffle(species_rows)

        if len(species_rows) == 1:
            # Keep singleton classes in training. They cannot be evaluated
            # as known classes if placed in validation.
            train_rows.extend(species_rows)
            singleton_species += 1
            continue

        n_val = round(len(species_rows) * val_fraction)
        n_val = max(1, min(n_val, len(species_rows) - 1))

        val_rows.extend(species_rows[:n_val])
        train_rows.extend(species_rows[n_val:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    for output_path, output_rows in (
        (train_path, train_rows),
        (val_path, val_rows),
    ):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(output_rows)

    print(f"Train: {len(train_rows)} specimens")
    print(f"Validation: {len(val_rows)} specimens")
    print(f"Singleton species kept in train: {singleton_species}")
    print(f"Saved: {train_path}")
    print(f"Saved: {val_path}")
    
if __name__ == "__main__":

    # output = "./data/manifest.csv"
    # with open("./csv/BIOSCAN_5M_Insect_Dataset_metadata.csv", 'r') as inputfile:
    #         header = inputfile.readline()
    #         write_to_file(Path(output), header)
    #         print(header)
    #         print(inputfile.readline())
    # paths = find_image(images_directory, "HELAC44435-21")
    # for path in paths:
    #     copy_image_to_directory(path, "./data/images")

    images_directory = Path.cwd().parent / "BIOSCAN"
    # prepare_manifest(images_directory)
    split_manifest(input_path="./data/manifest.csv", train_path="./data/train_manifest.csv", val_path="./data/val_manifest.csv")

    # convert_BIOSCAN_metadata(num_pairs=1000)
    print("completed")

