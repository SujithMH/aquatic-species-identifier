# Aquatic Animal Identifier - Quick Project Summary

## Project Overview
**True Agentic AI system** that identifies aquatic animal species from images. Combines CLIP-based similarity search with an **LLM-powered ReAct controller (Ollama + Llama 3.2 3B by default, optional Llama 3.1 8B)** for planning, tool selection, adaptive reasoning, self-reflection, and self-validation before returning confident predictions.

**Key Point:** NOT a CNN classifier - uses genuine agentic AI with autonomous decision-making, planning, reflection, and validation.

---

## Files & What They Do

### **main.py** - FastAPI Backend Server
- **Purpose:** Web server that handles HTTP requests
- **What it does:**
  - Creates FastAPI app with CORS enabled
  - Defines `/upload` POST endpoint
  - Receives image file from frontend
  - Tries the new `LLMAgenticController` (Ollama + Llama 3.2 3B by default) which issues tool calls and composes explanations
  - Falls back to `AquaticSpeciesAgent.identify_species()` if LLM/tooling fails
  - Returns JSON response with species info
- **Technologies:** FastAPI, Uvicorn, CORS middleware

### **agentic_controller.py** - LLM Planner/Explainer
- **Purpose:** ReAct-style controller that uses local Llama 3.x via Ollama (default `llama3.2:3b`, optional `llama3.1:8b`).
- **What it does:**
  - Loads a system prompt describing available tools.
  - Runs Thought → Action → Observation loops (max 6) until it can emit `FinalAnswer`.
  - Calls tools exposed in `agent_tools.py` (`extract_clip_features`, `retrieve_similar_species`, `get_species_metadata`).
  - Returns structured JSON plus the reasoning trace used by the frontend.

### **agent_tools.py** - Tool Bridge
- **Purpose:** Wraps deterministic operations so the LLM can call them safely.
- **Tools:**
  - `extract_clip_features`: runs CLIP on query image, caches vector id.
  - `retrieve_similar_species`: cosine similarity vs. `species_vectors.pkl`, returns top scores.
  - `get_species_metadata`: pulls scientific name, habitat, diet, type from `species.json`.

### **llm_client.py** - Ollama Wrapper
- **Purpose:** Tiny helper for hitting the local Ollama API with temperature controls and logging.

### **agent.py** - Deterministic Agent (Core Logic & Fallback)
- **Purpose:** Implements TRUE agentic AI with autonomous decision-making
- **Class:** `AquaticSpeciesAgent`
- **What it does:**

  1. **Initialization (`__init__`):**
     - Loads CLIP model (ViT-B/32) - vision transformer for feature extraction
     - Loads pre-computed dataset features from `species_vectors.pkl`
     - Loads species metadata from `species.json`
     - Initializes agent state tracking (reasoning chain, strategies)
  
  2. **Planning Phase (`plan_strategy`):**
     - **Agentic Behavior:** Analyzes image properties (aspect ratio, size)
     - **Autonomous Decision:** Chooses strategy (focused vs comprehensive comparison)
     - **Adaptive:** Different strategies for different image types
  
  3. **Feature Extraction (`extract_image_feature`):**
     - Converts image bytes to PIL Image
     - Preprocesses for CLIP (resize to 224x224, normalize)
     - Extracts 512-dimensional feature vector using CLIP
     - Normalizes vector (L2 normalization) for cosine similarity
  
  4. **Tool 1: Exact Match (`tool_exact_match`):**
     - Compares uploaded image to ALL dataset images
     - Computes cosine similarity scores
     - Returns ranked matches
  
  5. **Tool 2: Type Filtering (`tool_type_filtered_match`):**
     - **Agentic Behavior:** Analyzes animal type characteristics
     - **Autonomous Decision:** Filters candidates by dominant type
     - **Adaptive:** Focuses search when multiple types detected
  
  6. **Tool 3: Confidence Boost (`tool_confidence_boost`):**
     - **Agentic Behavior:** Validates top candidate
     - **Reasoning:** If metadata is complete, adjusts confidence
  
  7. **Reflection Phase (`reflect_on_results`):**
     - **Agentic Behavior:** Evaluates its own results
     - **Autonomous Decision:** Accept / Validate more / Reject
     - **Self-Aware:** Knows when confidence is good enough
  
  8. **Self-Validation (`self_validate`):**
     - **Agentic Behavior:** Checks if result makes logical sense
     - **Validates:** Consistency, score differences, multiple matches
     - **Rejects:** Results that don't pass validation
  
  9. **Species Identification (`identify_species`):**
     - **Complete Agentic Pipeline:**
       1. Plans strategy based on image
       2. Extracts features
       3. Executes exact match tool
       4. Reflects on results
       5. Adapts workflow (applies additional tools if needed)
       6. Self-validates result
       7. Returns final decision with reasoning chain
     - Returns JSON with species, confidence, metadata, reasoning chain

- **Technologies:** PyTorch, CLIP, NumPy, PIL, Pickle

### **extract_dataset_features.py** - Feature Extraction Script
- **Purpose:** One-time script to pre-compute CLIP features for all dataset images
- **What it does:**
  - Loads CLIP model
  - Recursively searches dataset folders for image files (.jpg, .png, etc.)
  - For each image:
    - Opens and preprocesses
    - Extracts CLIP feature vector (512-dim)
    - Normalizes vector
    - Stores with image path
  - Organizes by species name
  - Saves to `species_vectors.pkl` using pickle
- **Output:** Dictionary structure: `{species_name: [{"img_path": "...", "vector": [...]}, ...]}`
- **Why pre-compute:** Faster inference - only compare vectors, don't process images every time

### **species.json** - Species Metadata Database
- **Purpose:** Stores metadata for each species
- **Structure:** JSON array with objects containing:
  - `name`: Common name (e.g., "Red Mullet")
  - `scientific_name`: Latin name (e.g., "Mullus surmuletus")
  - `habitat`: Where species lives
  - `diet`: Feeding behavior
  - `type`: Category (fish, crustacean, etc.)
- **Used by:** `agent.py` to enrich responses with scientific names, habitats

### **species_vectors.pkl** - Pre-computed Feature Vectors
- **Purpose:** Stores CLIP feature vectors for all dataset images
- **Format:** Pickle-serialized Python dictionary
- **Structure:** `{species_name: [{"img_path": "...", "vector": [512 floats]}, ...]}`
- **Created by:** `extract_dataset_features.py`
- **Used by:** `agent.py` for fast image-to-image comparison

### **frontend/index.html** - Modern User Interface
- **Purpose:** Beautiful, minimal web interface for users
- **What it does:**
  - Modern gradient design (purple/blue)
  - File upload with drag-and-drop area
  - Image preview before upload
  - "Identify Species" button with animations
  - Clean results display (species, scientific name, type, habitat, confidence)
  - Smooth animations and transitions
- **JavaScript:**
  - FileReader API for preview
  - Fetch API to POST image to backend
  - Updates DOM with results
  - Loading states and error handling
- **Technologies:** HTML5, CSS3, Vanilla JavaScript
- **Design:** Modern, minimal, gradient-based with smooth animations

### **requirements.txt** - Python Dependencies
- Lists all required packages:
  - `fastapi`, `uvicorn` - Web framework
  - `torch`, `torchvision` - Deep learning (for CLIP)
  - `Pillow` - Image processing
  - `numpy` - Numerical computing
  - `python-multipart` - File uploads
  - CLIP (install separately via git)

---

## Technologies Used & Why

### **FastAPI**
- **What:** Modern Python web framework
- **Why:** Fast, easy to use, automatic API docs, async support

### **CLIP (ViT-B/32)**
- **What:** OpenAI's Vision-Language model (Vision Transformer)
- **Why:** 
  - Pre-trained on 400M image-text pairs
  - Extracts universal visual features
  - No training needed - works out of the box
  - Produces 512-dim feature vectors perfect for similarity matching
- **Model:** ViT-B/32 = Vision Transformer Base with 32x32 patches

### **PyTorch**
- **What:** Deep learning framework
- **Why:** Required by CLIP, handles tensor operations, GPU/CPU support

### **Ollama + Llama 3.x**
- **What:** Local LLM runtime plus Meta's Llama models (`llama3.2:3b` default for speed, `llama3.1:8b` optional for richer reasoning)
- **Why:** Provides a powerful planner/explainer without sending data to the cloud; powers the ReAct controller that orchestrates tool calls and crafts the final explanation.

### **Cosine Similarity**
- **What:** Mathematical measure of similarity between vectors
- **Formula:** `similarity = dot(a, b) / (||a|| × ||b||)`
- **Why:** 
  - Normalized vectors give range 0-1 (1 = identical, 0 = completely different)
  - Fast to compute
  - Works well with CLIP's normalized features

### **Pickle**
- **What:** Python serialization format
- **Why:** Efficient storage of feature vectors, fast loading

---

## How It Works (Step-by-Step)

### **Setup Phase (One-Time):**
1. Run `extract_dataset_features.py`
2. Script processes all images in dataset folders
3. Extracts CLIP features for each image
4. Saves to `species_vectors.pkl`

### **Runtime (Every Request) - Agentic AI Pipeline:**

1. **User uploads image** → Frontend sends POST to `/upload`

2. **FastAPI receives** → Reads image bytes

3. **LLM Controller Plans & Calls Tools**
   - `LLMAgenticController` (Llama 3.2 3B via Ollama by default) analyzes the task, decides which tool to run (feature extraction, similarity search, metadata), and loops until it can produce a `FinalAnswer`.
   - Every tool execution returns structured observations that the LLM reasons over.

4. **Deterministic Agent Flow (Tools)**
   - Tools ultimately reuse the original CLIP pipeline described below. If the LLM path fails, the legacy `AquaticSpeciesAgent` runs the same deterministic steps directly.

5. **AGENTIC STEP 1: PLAN**
   - Agent analyzes image properties (aspect ratio, size)
   - **Autonomous Decision:** Chooses strategy (focused vs comprehensive)
   - Records reasoning in chain

4. **AGENTIC STEP 2: EXECUTE**
   - Agent extracts CLIP features from uploaded image
   - Uses Tool 1: Exact Match - compares to all dataset images
   - Computes cosine similarity scores
   - Ranks all matches

5. **AGENTIC STEP 3: REFLECT**
   - Agent evaluates its own results
   - **Autonomous Decision:**
     - High confidence (>50%) → Accept
     - Moderate (30-50%) → Apply validation tools
     - Low (<30%) → Reject

6. **AGENTIC STEP 4: ADAPT**
   - If moderate confidence:
     - Uses Tool 2: Type Filtering
     - Uses Tool 3: Confidence Boost
   - Adapts workflow based on reflection

7. **AGENTIC STEP 5: VALIDATE**
   - Agent self-validates result
   - Checks logical consistency
   - Validates score differences
   - Rejects if validation fails

8. **AGENTIC STEP 6: DECIDE**
   - Agent makes final decision
   - Retrieves metadata from `species.json`
   - Returns result with reasoning chain

9. **Frontend displays** results (species, scientific name, type, habitat, confidence)

---

## Key Technical Details

### **CLIP Feature Extraction:**
- Input: Image (any size)
- Preprocessing: Resize to 224x224, normalize to [-1, 1]
- Model: ViT-B/32 encoder
- Output: 512-dimensional normalized vector
- Time: ~0.1-0.5 seconds per image (CPU)

### **Similarity Matching:**
- Method: Cosine similarity (dot product of normalized vectors)
- Range: 0.0 to 1.0 (1.0 = identical)
- Speed: ~0.01 seconds for thousands of comparisons
- Algorithm: O(n) where n = number of dataset images

### **Confidence Threshold:**
- Default: 30% (0.30)
- Below threshold → Returns "Unknown Species"
- Prevents false positives from low-confidence matches

### **Agentic AI Features:**
- **Planning:** Analyzes image before processing, chooses strategy
- **Reflection:** Evaluates own results, decides next action
- **Adaptation:** Changes workflow based on confidence
- **Self-Validation:** Checks logical consistency
- **Tool Selection:** Chooses which tools to use dynamically
- **Reasoning Chain:** Tracks every decision and why

### **Error Handling:**
- Validates feature vectors (no NaN/inf)
- Validates similarity scores
- Handles missing files gracefully
- Returns user-friendly error messages

---

## Dataset Structure
```
data/Fish_Dataset/Fish_Dataset/
  ├── Black Sea Sprat/
  ├── Gilt-Head Bream/
  ├── Hourse Mackerel/
  ├── Red Mullet/
  ├── Red Sea Bream/
  ├── Sea Bass/
  ├── Shrimp/
  ├── Striped Red Mullet/
  ├── Trout/
  ├── jellyfish/
  │     ├── barrel_jellyfish/
  │     ├── blue_jellyfish/
  │     ├── compass_jellyfish/
  │     ├── lions_mane_jellyfish/
  │     ├── mauve_stinger_jellyfish/
  │     └── Moon_jellyfish/
  ├── octopus/
  └── Sea Turtle/
```

**Total:** 20+ species (tens of thousands of images). Rerun `extract_dataset_features.py` whenever folders change.

---

## API Response Format
```json
{
  "species": "Red Mullet",
  "scientific_name": "Mullus surmuletus",
  "confidence": 87.45,
  "habitat": "Sandy and muddy sea floors, Mediterranean and Eastern Atlantic",
  "type": "fish",
  "reasoning_chain": [
    "🚀 Agentic AI Pipeline Started",
    "🤔 Planning: Analyzing image...",
    "✅ Feature extraction successful",
    "🔎 Reflection: High confidence 87.45% - result is reliable",
    "✅ Final decision: Red Mullet with 87.45% confidence"
  ],
  "agent_strategies": ["comprehensive_comparison"]
}
```

---

## Why "Agentic AI"?
- **Autonomous Planning:** Decides strategy before processing
- **Adaptive Reasoning:** Changes approach based on results
- **Self-Reflection:** Evaluates its own confidence
- **Self-Validation:** Checks if result makes logical sense
- **Tool Selection:** Chooses which tools to use dynamically
- **Transparent Reasoning:** Shows complete thinking process
- **Not Fixed Pipeline:** Makes decisions at every step

---

## Commands to Run
```powershell
# 0. (One-time) Start Ollama + pull Llama model
ollama serve               # skip if running
ollama pull llama3.2:3b
# optional higher-quality model:
ollama pull llama3.1:8b

# 1. Activate virtual environment
cd "C:\Amogh\College Works\mini project\1"
.\agentic-venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git

# 3. Extract features / refresh embeddings
python extract_dataset_features.py

# 4. Start server (LLM controller + fallback agent)
uvicorn main:app --reload

# 5. Open frontend/index.html in browser
```

---

## Key Differences from CNN Approach
| CNN Classifier | This Agentic AI |
|----------------|-----------------|
| Trained end-to-end | Uses pre-trained CLIP |
| Black-box predictions | Explainable reasoning |
| Single output | Multi-step process |
| Fixed pipeline | Adaptive workflow |
| No self-awareness | Self-reflection & validation |
| Hard to debug | Transparent decisions |
| Needs training data | Works with any dataset |

---

**This is a complete TRUE agentic AI system for aquatic animal identification with autonomous decision-making, planning, reflection, and validation.**
