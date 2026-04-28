import hashlib
import io
import json
import os
import pickle
from typing import Dict, List, Optional

import clip
import numpy as np
import torch
from PIL import Image


class AgentToolset:
    """
    Collection of callable tools that the LLM controller can invoke.

    Each tool returns JSON-friendly data so the LLM can reason about the
    results while the numeric work happens locally.
    """

    def __init__(
        self,
        dataset_vectors_path: str = "species_vectors.pkl",
        metadata_path: str = "species.json",
        device: str = "cpu",
    ):
        self.device = device
        self.model, self.preprocess = clip.load("ViT-B/32", device=device)

        if not os.path.exists(dataset_vectors_path):
            raise FileNotFoundError(
                f"Missing dataset features file: {dataset_vectors_path}. "
                "Run extract_dataset_features.py first."
            )
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(
                f"Missing metadata file: {metadata_path}. "
                "Add entries for every species."
            )

        with open(dataset_vectors_path, "rb") as f:
            self.species_vectors: Dict[str, List[Dict]] = pickle.load(f)

        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata_list = json.load(f)
        self.species_metadata: Dict[str, Dict] = {entry["name"]: entry for entry in metadata_list}

        self.vector_cache: Dict[str, np.ndarray] = {}
        self.total_examples = sum(len(v) for v in self.species_vectors.values())

    def extract_clip_features(self, image_bytes: bytes, image_ref: str = "query_image") -> Dict:
        """Returns vector id plus a short summary for the LLM."""
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        vector = image_features.cpu().numpy().flatten()
        vector_id = hashlib.md5(image_bytes).hexdigest()
        self.vector_cache[vector_id] = vector

        return {
            "tool": "extract_clip_features",
            "vector_id": vector_id,
            "image_ref": image_ref,
            "vector_preview": f"{vector[:5].tolist()} ...",
            "dimension": len(vector),
        }

    def retrieve_similar_species(self, vector_id: str, top_k: int = 5) -> Dict:
        if vector_id not in self.vector_cache:
            raise ValueError(f"Unknown vector_id: {vector_id}. Call extract_clip_features first.")

        query_vec = self.vector_cache[vector_id]
        scores: List[Dict] = []

        for species, examples in self.species_vectors.items():
            best_score = None
            best_path = None
            for ex in examples:
                db_vec = np.array(ex["vector"]).flatten()
                sim = float(np.dot(query_vec, db_vec))
                if not (np.isnan(sim) or np.isinf(sim)):
                    if best_score is None or sim > best_score:
                        best_score = sim
                        best_path = ex.get("img_path")
            if best_score is not None:
                scores.append(
                    {
                        "species": species,
                        "score": round(best_score * 100, 2),
                        "sample_image": os.path.basename(best_path) if best_path else "",
                    }
                )

        scores.sort(key=lambda item: item["score"], reverse=True)
        return {
            "tool": "retrieve_similar_species",
            "vector_id": vector_id,
            "top_matches": scores[:top_k],
            "dataset_examples": self.total_examples,
        }

    def get_species_metadata(self, species_name: str) -> Dict:
        metadata = self.species_metadata.get(species_name)
        if metadata:
            return {
                "tool": "get_species_metadata",
                "species": species_name,
                "metadata": metadata,
            }
        return {
            "tool": "get_species_metadata",
            "species": species_name,
            "metadata": {},
            "warning": "Species not found in local metadata file.",
        }


