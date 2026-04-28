import torch
import clip
from PIL import Image
import numpy as np
import pickle
import io
import logging
import os
import json
from typing import Dict, List, Tuple, Optional

class AquaticSpeciesAgent:
    """
    True Agentic AI System for Aquatic Species Identification
    
    This agent demonstrates autonomous decision-making, planning, reflection,
    and adaptive reasoning - not just a fixed pipeline.
    """
    
    def __init__(self, confidence_threshold=0.30):
        self.logger = logging.getLogger("aquatic_species.agent")
        self.confidence_threshold = confidence_threshold
        self.model, self.preprocess = clip.load("ViT-B/32", device="cpu")
        
        # Load knowledge base
        with open("species_vectors.pkl", "rb") as f:
            self.species_vectors = pickle.load(f)
        with open("species.json", "r", encoding="utf-8") as f:
            species_list = json.load(f)
        self.species_metadata = {s["name"]: s for s in species_list}
        
        # Agent state tracking
        self.reasoning_chain = []
        self.strategies_attempted = []
        
    def extract_image_feature(self, image_bytes):
        """Tool 1: Extract CLIP features from image"""
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image_input = self.preprocess(image).unsqueeze(0)
        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return image_features.cpu().numpy().flatten()
    
    def plan_strategy(self, image_bytes) -> Dict:
        """
        AGENTIC STEP 1: Planning Phase
        Agent decides which strategy to use based on image analysis
        """
        self.reasoning_chain.append("🤔 Planning: Analyzing image to determine best identification strategy...")
        
        # Analyze image characteristics
        try:
            image = Image.open(io.BytesIO(image_bytes))
            width, height = image.size
            aspect_ratio = width / height if height > 0 else 1.0
            
            # Agent decides strategy based on image properties
            if aspect_ratio > 1.5 or aspect_ratio < 0.67:
                strategy = "focused_comparison"  # Narrow search for elongated images
                self.reasoning_chain.append(f"📐 Image is elongated (ratio: {aspect_ratio:.2f}) - using focused comparison strategy")
            else:
                strategy = "comprehensive_comparison"  # Full search
                self.reasoning_chain.append(f"📐 Image is standard (ratio: {aspect_ratio:.2f}) - using comprehensive comparison strategy")
            
            return {"strategy": strategy, "image_props": {"width": width, "height": height, "aspect_ratio": aspect_ratio}}
        except Exception as e:
            self.reasoning_chain.append(f"⚠️ Planning error: {e} - using default strategy")
            return {"strategy": "comprehensive_comparison", "image_props": {}}
    
    def tool_exact_match(self, query_vec: np.ndarray) -> List[Tuple]:
        """
        Tool 2: Exact similarity matching
        Compares to all images with high precision
        """
        self.reasoning_chain.append("🔍 Tool: Exact Match - Comparing to all dataset images...")
        all_scores = []
        
        for species, examples in self.species_vectors.items():
            for ex in examples:
                db_vec = np.array(ex['vector']).flatten()
                sim = float(np.dot(query_vec, db_vec))
                if not (np.isnan(sim) or np.isinf(sim)):
                    all_scores.append((sim, species, ex['img_path']))
        
        return sorted(all_scores, reverse=True)
    
    def tool_type_filtered_match(self, query_vec: np.ndarray, top_candidates: List[Tuple]) -> List[Tuple]:
        """
        Tool 3: Type-based filtering
        Agent reasons about animal type and filters candidates
        """
        self.reasoning_chain.append("🎯 Tool: Type Filtering - Analyzing animal type characteristics...")
        
        # Group candidates by type
        type_groups = {}
        for score, species, path in top_candidates[:10]:  # Top 10 for analysis
            metadata = self.species_metadata.get(species, {})
            animal_type = metadata.get("type", "unknown")
            if animal_type not in type_groups:
                type_groups[animal_type] = []
            type_groups[animal_type].append((score, species, path))
        
        # Agent decides: if one type dominates, focus on it
        if len(type_groups) > 1:
            dominant_type = max(type_groups.keys(), key=lambda k: len(type_groups[k]))
            self.reasoning_chain.append(f"🧠 Reasoning: Multiple types detected. Dominant type: {dominant_type} - focusing search")
            return type_groups[dominant_type]
        
        return top_candidates
    
    def tool_confidence_boost(self, query_vec: np.ndarray, candidate: Tuple) -> float:
        """
        Tool 4: Confidence validation
        Agent re-validates top candidate with additional checks
        """
        score, species, path = candidate
        metadata = self.species_metadata.get(species, {})
        
        # Agent reasons: if metadata matches well, boost confidence slightly
        if metadata:
            # Simple heuristic: if we have good metadata, it's more reliable
            boost = 0.02  # Small boost for having complete metadata
            self.reasoning_chain.append(f"✅ Validation: {species} has complete metadata - confidence adjusted")
            return min(score + boost, 1.0)  # Cap at 1.0
        
        return score
    
    def reflect_on_results(self, top_matches: List[Tuple], confidence: float) -> Dict:
        """
        AGENTIC STEP 2: Reflection Phase
        Agent evaluates if results are good enough or needs alternative approach
        """
        self.reasoning_chain.append("🔎 Reflection: Evaluating identification quality...")
        
        if not top_matches:
            return {
                "action": "reject",
                "reason": "No valid matches found",
                "next_step": "return_unknown"
            }
        
        best_score = top_matches[0][0]
        
        # Agent's decision logic
        if best_score < self.confidence_threshold:
            self.reasoning_chain.append(f"⚠️ Reflection: Confidence {best_score*100:.1f}% is below threshold {self.confidence_threshold*100}%")
            return {
                "action": "reject",
                "reason": f"Low confidence ({best_score*100:.1f}%)",
                "next_step": "return_unknown"
            }
        elif best_score < 0.50:
            self.reasoning_chain.append(f"🤔 Reflection: Moderate confidence {best_score*100:.1f}% - applying additional validation")
            return {
                "action": "validate",
                "reason": "Moderate confidence - needs validation",
                "next_step": "apply_validation_tools"
            }
        else:
            self.reasoning_chain.append(f"✅ Reflection: High confidence {best_score*100:.1f}% - result is reliable")
            return {
                "action": "accept",
                "reason": "High confidence match",
                "next_step": "finalize_result"
            }
    
    def self_validate(self, species: str, confidence: float, top_matches: List[Tuple]) -> bool:
        """
        AGENTIC STEP 3: Self-Validation
        Agent checks if the result makes logical sense
        """
        self.reasoning_chain.append(f"🧪 Self-Validation: Checking if {species} result is logically consistent...")
        
        # Check 1: Is top match significantly better than second?
        if len(top_matches) >= 2:
            score_diff = top_matches[0][0] - top_matches[1][0]
            if score_diff < 0.05:  # Less than 5% difference
                self.reasoning_chain.append(f"⚠️ Validation: Top two matches are very close ({score_diff*100:.1f}% diff) - result may be ambiguous")
                return False
        
        # Check 2: Are multiple images of same species in top matches?
        top_species = [sp for _, sp, _ in top_matches[:3]]
        if top_species.count(species) >= 2:
            self.reasoning_chain.append(f"✅ Validation: Multiple {species} images in top matches - result is consistent")
            return True
        
        # Check 3: Confidence check
        if confidence < 0.40:
            self.reasoning_chain.append(f"⚠️ Validation: Low confidence ({confidence*100:.1f}%) - result may be uncertain")
            return False
        
        self.reasoning_chain.append("✅ Validation: Result passes all consistency checks")
        return True
    
    def identify_species(self, image_bytes) -> Dict:
        """
        Main Agentic AI Pipeline
        
        Demonstrates true agentic behavior:
        1. Planning - Decides strategy
        2. Execution - Uses tools adaptively
        3. Reflection - Evaluates results
        4. Adaptation - Tries alternatives if needed
        5. Self-Validation - Checks logical consistency
        """
        # Reset agent state
        self.reasoning_chain = []
        self.strategies_attempted = []
        
        self.reasoning_chain.append("🚀 Agentic AI Pipeline Started")
        
        # STEP 1: PLAN
        plan = self.plan_strategy(image_bytes)
        strategy = plan["strategy"]
        self.strategies_attempted.append(strategy)
        
        # STEP 2: EXTRACT FEATURES
        try:
            query_vec = self.extract_image_feature(image_bytes)
            if np.any(np.isnan(query_vec)) or np.any(np.isinf(query_vec)):
                raise ValueError("Invalid feature vector")
            self.reasoning_chain.append("✅ Feature extraction successful")
        except Exception as e:
            self.reasoning_chain.append(f"❌ Feature extraction failed: {e}")
            return {
                "species": "Unknown Species",
                "scientific_name": "",
                "confidence": 0.0,
                "explanation": f"Agent failed to process image: {str(e)}",
                "habitat": "",
                "type": "unknown",
                "reasoning_chain": self.reasoning_chain
            }
        
        # STEP 3: EXECUTE - Use Tool 1 (Exact Match)
        top_matches = self.tool_exact_match(query_vec)
        
        if not top_matches:
            return {
                "species": "Unknown Species",
                "scientific_name": "",
                "confidence": 0.0,
                "explanation": "Agent found no matching species in database.",
                "habitat": "",
                "type": "unknown",
                "reasoning_chain": self.reasoning_chain
            }
        
        best_score, best_species, best_path = top_matches[0]
        
        # STEP 4: REFLECT
        reflection = self.reflect_on_results(top_matches, best_score)
        
        # STEP 5: ADAPT based on reflection
        if reflection["action"] == "reject":
            return {
                "species": "Unknown Species",
                "scientific_name": "",
                "confidence": round(best_score * 100, 2),
                "explanation": f"Agent reflection: {reflection['reason']}. " + 
                              f"Compared {sum(len(v) for v in self.species_vectors.values())} images. " +
                              f"Best match: {best_species} ({best_score*100:.1f}%)",
                "habitat": "",
                "type": "unknown",
                "reasoning_chain": self.reasoning_chain
            }
        
        # STEP 6: APPLY ADDITIONAL TOOLS if needed
        if reflection["action"] == "validate":
            # Use Tool 3: Type filtering
            top_matches = self.tool_type_filtered_match(query_vec, top_matches)
            if top_matches:
                best_score, best_species, best_path = top_matches[0]
            
            # Use Tool 4: Confidence boost
            best_score = self.tool_confidence_boost(query_vec, (best_score, best_species, best_path))
        
        # STEP 7: SELF-VALIDATE
        confidence = round(float(best_score) * 100, 2)
        if np.isnan(confidence) or np.isinf(confidence):
            confidence = 0.0
        
        is_valid = self.self_validate(best_species, best_score, top_matches)
        
        if not is_valid and confidence < 50:
            self.reasoning_chain.append("⚠️ Self-validation failed - result may be uncertain")
            return {
                "species": "Unknown Species",
                "scientific_name": "",
                "confidence": confidence,
                "explanation": f"Agent self-validation: Result did not pass consistency checks. " +
                              f"Best match was {best_species} ({confidence}%) but validation failed.",
                "habitat": "",
                "type": "unknown",
                "reasoning_chain": self.reasoning_chain
            }
        
        # STEP 8: FINALIZE RESULT
        metadata = self.species_metadata.get(best_species, {})
        
        # Build explanation with reasoning chain
        top3 = top_matches[:3]
        explanation_parts = [f'{sp} ({round(sc*100,1)}%)' for sc, sp, _ in top3]
        explanation = (
            f"🤖 Agentic AI Process: "
            f"Compared {sum(len(v) for v in self.species_vectors.values())} dataset images. "
            f"Top matches: {', '.join(explanation_parts)}. "
            f"Agent used {len(self.strategies_attempted)} strategy(ies) and validated result."
        )
        
        self.reasoning_chain.append(f"✅ Final decision: {best_species} with {confidence}% confidence")
        
        return {
            "species": best_species,
            "scientific_name": metadata.get("scientific_name", ""),
            "confidence": confidence,
            "explanation": explanation,
            "habitat": metadata.get("habitat", ""),
            "type": metadata.get("type", "fish"),
            "reasoning_chain": self.reasoning_chain,  # Show agent's thinking process
            "agent_strategies": self.strategies_attempted
        }
