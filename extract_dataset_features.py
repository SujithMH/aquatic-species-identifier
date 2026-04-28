import os
import torch
import clip
from PIL import Image
import numpy as np
import pickle

DATASET_ROOT = r"C:\Amogh\College Works\mini project\1\data\Fish_Dataset\Fish_Dataset"
DEVICE = "cpu"

# Check if path exists
if not os.path.exists(DATASET_ROOT):
    print(f"❌ Error: Dataset path not found: {DATASET_ROOT}")
    print("Please check the path and update DATASET_ROOT in extract_dataset_features.py")
    exit(1)

print(f"✅ Using dataset path: {DATASET_ROOT}")

model, preprocess = clip.load("ViT-B/32", device=DEVICE)
species_vectors = {}

# Image file extensions to process
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp'}

def is_image_file(filename):
    return any(filename.lower().endswith(ext) for ext in IMAGE_EXTENSIONS)

def find_images_in_folder(folder_path):
    """Recursively find all image files in a folder"""
    image_files = []
    for item in os.listdir(folder_path):
        item_path = os.path.join(folder_path, item)
        if os.path.isfile(item_path) and is_image_file(item):
            image_files.append(item_path)
        elif os.path.isdir(item_path):
            # Recursively search in subfolders
            image_files.extend(find_images_in_folder(item_path))
    return image_files

for species in os.listdir(DATASET_ROOT):
    species_dir = os.path.join(DATASET_ROOT, species)
    if not os.path.isdir(species_dir): continue
    vectors = []
    image_files = find_images_in_folder(species_dir)
    print(f"\nProcessing {species}: Found {len(image_files)} image(s)")
    for img_path in image_files:
        try:
            image = Image.open(img_path).convert("RGB")
            image_input = preprocess(image).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                image_features = model.encode_image(image_input)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            vectors.append({"img_path": img_path, "vector": image_features.cpu().numpy().tolist()})
            print(f"  ✅ Extracted: {os.path.basename(img_path)}")
        except Exception as e:
            print(f"  ❌ Failed: {img_path} -- {e}")
    if vectors:
        species_vectors[species] = vectors
        print(f"  Saved {len(vectors)} feature vector(s) for {species}")

with open("species_vectors.pkl", "wb") as f:
    pickle.dump(species_vectors, f)

print("✅ Feature extraction complete and saved to species_vectors.pkl")
