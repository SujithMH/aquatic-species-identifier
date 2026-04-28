# Aquatic Animal Identifier - Complete Project Documentation

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [System Architecture](#system-architecture)
3. [Technology Stack](#technology-stack)
4. [Project Structure](#project-structure)
5. [Agentic AI Pipeline](#agentic-ai-pipeline)
6. [Component Details](#component-details)
7. [Setup & Installation](#setup--installation)
8. [How It Works](#how-it-works)
9. [Key Features](#key-features)
10. [Technical Implementation Details](#technical-implementation-details)

---

## 🎯 Project Overview

### **Project Name:** Aquatic Animal Identifier using Agentic AI

### **Purpose:**
A web-based application that identifies aquatic animal species from uploaded images using **TRUE Agentic AI** (not a simple CNN classifier). The system now combines a deterministic CLIP-based agent with an **LLM-powered ReAct controller (Ollama + Llama 3.2 3B by default, optional Llama 3.1 8B)** that plans tool usage, reflects on results, and composes rich explanations.

### **Key Distinction:**
- **NOT a black-box deep learning classifier**
- **Hybrid Agentic AI Stack:** Local CLIP similarity engine + LLM controller orchestrated through ReAct
- **Autonomous Reasoning:** Planning, tool selection, adaptive loops, and self-validation
- **Image-to-Image Matching:** Compares uploads directly to dataset images using CLIP vectors
- **Transparent & Explainable:** Deterministic reasoning chain plus LLM thoughts/actions logged per request
- **Modern UI:** Beautiful, minimal gradient-based frontend

---

## 🏗️ System Architecture

### **High-Level Architecture:**

```
User Uploads Image
    ↓
FastAPI Backend (main.py)
    ↓
LLM Agentic Controller (agentic_controller.py)
    ├── Talks to local Llama 3.x via Ollama (default 3.2 3B)
    ├── Issues tool calls (AgentToolset) using ReAct loop
    ├── Tools call deterministic CLIP pipeline & metadata
    └── Produces FinalAnswer JSON with explanation & reasoning trace
    ↓
Fallback: AquaticSpeciesAgent (agent.py) if LLM unavailable
    ↓
Return JSON Response → Frontend displays results
```

### **Agentic AI Pipeline Flow:**

1. **Planning Phase:**
   - Agent analyzes image properties (aspect ratio, size)
   - **Autonomous Decision:** Chooses strategy (focused vs comprehensive)
   - Records reasoning in chain

2. **Execution Phase:**
   - Extracts CLIP features from uploaded image
   - Uses Tool 1: Exact Match - compares to all dataset images
   - Computes cosine similarity scores
   - Ranks all matches

3. **Reflection Phase:**
   - Agent evaluates its own results
   - **Autonomous Decision:**
     - High confidence (>50%) → Accept
     - Moderate (30-50%) → Apply validation tools
     - Low (<30%) → Reject

4. **Adaptation Phase:**
   - If moderate confidence:
     - Uses Tool 2: Type Filtering
     - Uses Tool 3: Confidence Boost
   - Adapts workflow based on reflection

5. **Validation Phase:**
   - Agent self-validates result
   - Checks logical consistency
   - Validates score differences
   - Rejects if validation fails

6. **Decision Phase:**
   - Agent makes final decision
   - Retrieves metadata from `species.json`
   - Returns result with reasoning chain

---

## 💻 Technology Stack

### **Backend:**
- **Python 3.11** (or 3.10/3.12 - CLIP doesn't support Python 3.13 yet)
- **FastAPI** - Modern web framework for building APIs
- **Uvicorn** - ASGI server to run FastAPI
- **OpenAI CLIP** - Vision-language model for feature extraction
- **PyTorch** - Deep learning framework (required by CLIP)
- **Pillow (PIL)** - Image processing
- **NumPy** - Numerical computations
- **Pickle** - Serialization for storing feature vectors

### **Frontend:**
- **HTML5** - Structure
- **CSS3** - Modern styling with gradients and animations
- **JavaScript (Vanilla)** - Client-side interactivity
- **Fetch API** - HTTP requests to backend

### **AI/ML:**
- **CLIP (ViT-B/32)** - Vision Transformer model for image feature extraction
- **Cosine Similarity** - Distance metric for comparing feature vectors

---

## 📁 Project Structure

```
project-root/
│
├── main.py                          # FastAPI backend server
├── agent.py                         # Deterministic agentic pipeline (CLIP)
├── agent_tools.py                   # Shared toolset (feature extraction, similarity, metadata)
├── agentic_controller.py            # Llama-powered ReAct controller
├── llm_client.py                    # Thin wrapper around Ollama chat API
├── extract_dataset_features.py      # Script to pre-compute dataset features
├── species.json                     # Database of aquatic species metadata
├── species_vectors.pkl              # Pre-computed CLIP features
├── requirements.txt                 # Python dependencies
│
├── frontend/
│   └── index.html                   # Modern user interface
│
├── data/
│   └── Fish_Dataset/
│       └── Fish_Dataset/
│           ├── Black Sea Sprat/ ...
│           ├── ...
│           ├── Trout/
│           ├── jellyfish/           # umbrella folder with sub-types (barrel, blue, compass, lion's mane, mauve stinger, moon)
│           └── octopus/, sea_turtle/ # newly added species folders
│
└── PROJECT_DOCUMENTATION.md          # This file
```

---

## 🤖 Agentic AI Pipeline

### **What Makes It "Agentic"?**

This system implements **TRUE agentic AI** with the following capabilities. In LLM mode, the ReAct controller plans which tool to call next (feature extraction, similarity lookup, metadata fetch), interprets observations, and only emits a final answer after cross-checking confidence and habitat data. If the controller is offline, the legacy deterministic agent reproduces the same multi-step reasoning autonomously.

1. **Autonomous Planning** - Agent decides strategy before processing
2. **Adaptive Reasoning** - Changes approach based on results
3. **Self-Reflection** - Evaluates its own confidence
4. **Self-Validation** - Checks if result makes logical sense
5. **Tool Selection** - Chooses which tools to use dynamically
6. **Transparent Reasoning** - Shows complete thinking process

### **Agentic AI Workflow:**

```
1. PLAN
   ↓ Agent analyzes image → decides strategy
   
2. EXECUTE
   ↓ Agent uses Tool 1 (Exact Match)
   
3. REFLECT
   ↓ Agent evaluates results
   ↓ Is confidence good? → Decide next step
   
4. ADAPT
   ↓ If moderate confidence → Use Tool 2 & 3
   ↓ If low confidence → Reject
   
5. VALIDATE
   ↓ Agent checks logical consistency
   ↓ Does result make sense?
   
6. DECIDE
   ↓ Accept or Reject based on validation
   
7. EXPLAIN
   ↓ Agent explains its reasoning chain
```

### **Why Not CNN?**

- **CNN:** Trained end-to-end, black-box, hard to explain decisions, fixed pipeline
- **Agentic AI:** Step-by-step reasoning, explainable, transparent decision-making, adaptive workflow

---

## 📄 Component Details

### **1. main.py (FastAPI Backend)**

**Purpose:** Web server that handles HTTP requests

**Key Components:**
- FastAPI app initialization
- CORS middleware (allows frontend to communicate)
- `/upload` endpoint (POST) - accepts image files
- Error handling and logging
- Instantiates both `LLMAgenticController` and `AquaticSpeciesAgent` (fallback)

**API Endpoint:**
```
POST /upload
Content-Type: multipart/form-data
Body: file (image file)

Response:
{
  "species": "Red Mullet",
  "scientific_name": "Mullus surmuletus",
  "confidence": 87.45,
  "habitat": "Sandy and muddy sea floors",
  "type": "fish",
  "reasoning_chain": [...],
  "agent_strategies": ["comprehensive_comparison"]
}
```

---

### **2. agentic_controller.py (LLM ReAct Orchestrator)**

**Purpose:** High-level planner/explainer that uses a local Llama 3.x model (via Ollama) to decide which tool to run next and to generate the final narrative (default `llama3.2:3b`, optional `llama3.1:8b`).

**Key Behaviors:**
- Loads the system prompt describing tools and output schema.
- Runs a ReAct loop: `Thought → Action → Observation` until it can emit `FinalAnswer`.
- Supports up to 6 reasoning steps per request.
- Persists reasoning trace so the frontend can surface LLM “thoughts.”
- Automatically falls back on deterministic agent if any LLM/tool call fails.

**Files involved:** `agentic_controller.py`, `llm_client.py`, `agent_tools.py`.

### **3. agent_tools.py (Shared Toolset)**

**Purpose:** Bridges the deterministic CLIP pipeline to the LLM. Each method is exposed as a tool with JSON-friendly output.

**Tools:**
1. `extract_clip_features` – returns vector id + summary (uses cached CLIP model).
2. `retrieve_similar_species` – runs cosine similarity against `species_vectors.pkl`, returns top matches with score percentages.
3. `get_species_metadata` – fetches metadata (scientific name, habitat, diet, type) from `species.json`.

### **4. llm_client.py (Ollama Wrapper)**

**Purpose:** Minimal helper that calls the local Ollama REST API, handles temperature settings, and logs failures.

### **5. agent.py (Deterministic Agent - Fallback and Tool Logic Reference)**

**Purpose:** Core AI logic - implements TRUE agentic AI pipeline

**Class: `AquaticSpeciesAgent`**

**Methods:**

#### **`__init__(self)`**
- Loads CLIP model (ViT-B/32) into memory
- Loads pre-computed feature vectors from `species_vectors.pkl`
- Loads species metadata from `species.json`
- Initializes agent state tracking (reasoning chain, strategies)

#### **`plan_strategy(self, image_bytes)`**
**AGENTIC STEP 1: Planning Phase**
- Analyzes image properties (width, height, aspect ratio)
- **Autonomous Decision:** Chooses strategy based on image characteristics
  - Elongated images → focused comparison
  - Standard images → comprehensive comparison
- Records reasoning in chain

#### **`extract_image_feature(self, image_bytes)`**
**Tool 1: Feature Extraction**
- Converts image bytes to PIL Image
- Preprocesses image for CLIP (resize, normalize)
- Extracts 512-dimensional feature vector
- Normalizes vector (L2 normalization)
- Returns numpy array

#### **`tool_exact_match(self, query_vec)`**
**Tool 2: Exact Similarity Matching**
- Compares uploaded image vector to all dataset image vectors
- Computes cosine similarity scores
- Returns ranked list of matches

#### **`tool_type_filtered_match(self, query_vec, top_candidates)`**
**Tool 3: Type-Based Filtering**
- **Agentic Behavior:** Analyzes animal type characteristics
- Groups candidates by type (fish, crustacean, etc.)
- **Autonomous Decision:** If one type dominates, focuses search on that type
- Returns filtered candidates

#### **`tool_confidence_boost(self, query_vec, candidate)`**
**Tool 4: Confidence Validation**
- **Agentic Behavior:** Re-validates top candidate
- Checks if metadata is complete
- Adjusts confidence slightly if metadata is good
- Returns adjusted confidence score

#### **`reflect_on_results(self, top_matches, confidence)`**
**AGENTIC STEP 2: Reflection Phase**
- **Agentic Behavior:** Evaluates its own results
- **Autonomous Decision:**
  - High confidence (>50%) → Accept
  - Moderate (30-50%) → Validate more
  - Low (<30%) → Reject
- Returns action plan for next step

#### **`self_validate(self, species, confidence, top_matches)`**
**AGENTIC STEP 3: Self-Validation**
- **Agentic Behavior:** Checks if result makes logical sense
- Validates:
  - Are top matches close together? (ambiguous)
  - Do multiple images of same species appear? (consistent)
  - Is confidence reasonable?
- Returns True/False

#### **`identify_species(self, image_bytes)`**
**Main Agentic AI Pipeline:**
1. **PLAN:** Analyzes image, chooses strategy
2. **EXECUTE:** Extracts features, uses Tool 1 (Exact Match)
3. **REFLECT:** Evaluates results, decides next action
4. **ADAPT:** If moderate confidence, uses Tool 2 & 3
5. **VALIDATE:** Self-validates result
6. **DECIDE:** Accepts or rejects based on validation
7. **EXPLAIN:** Returns result with reasoning chain

**Key Algorithm:**
```python
# Planning
strategy = plan_strategy(image_bytes)

# Feature Extraction
query_vec = extract_image_feature(image_bytes)

# Exact Match
top_matches = tool_exact_match(query_vec)

# Reflection
reflection = reflect_on_results(top_matches, confidence)

# Adaptation (if needed)
if reflection["action"] == "validate":
    top_matches = tool_type_filtered_match(query_vec, top_matches)
    confidence = tool_confidence_boost(query_vec, top_matches[0])

# Self-Validation
is_valid = self_validate(species, confidence, top_matches)

# Final Decision
return result with reasoning_chain
```

---

### **3. extract_dataset_features.py (Feature Extraction Script)**

**Purpose:** One-time script to pre-compute CLIP features for all dataset images

**What It Does:**
1. Loads CLIP model
2. Recursively searches dataset folders for image files
3. For each image:
   - Opens and preprocesses image
   - Extracts CLIP feature vector
   - Normalizes vector
   - Stores with image path
4. Organizes by species name
5. Saves to `species_vectors.pkl` using pickle

**Output Format:**
```python
{
  "Red Mullet": [
    {"img_path": "path/to/image1.jpg", "vector": [0.1, 0.2, ...]},
    {"img_path": "path/to/image2.jpg", "vector": [0.3, 0.4, ...]},
    ...
  ],
  "Sea Bass": [...],
  ...
}
```

**Why Pre-compute?**
- Faster inference (no need to process dataset images on every request)
- Efficient storage (vectors are smaller than images)
- Enables real-time matching

---

### **4. species.json (Species Database)**

**Purpose:** Metadata database for aquatic species

**Structure:**
```json
[
  {
    "name": "Red Mullet",
    "scientific_name": "Mullus surmuletus",
    "habitat": "Sandy and muddy sea floors",
    "diet": "Carnivore",
    "type": "fish"
  },
  ...
]
```

**Fields:**
- `name`: Common name
- `scientific_name`: Latin binomial name
- `habitat`: Where species lives
- `diet`: Feeding behavior
- `type`: Category (fish, crustacean, etc.)

**Usage:** Agent uses this to enrich responses with scientific names, habitats, etc.

---

### **5. frontend/index.html (User Interface)**

**Purpose:** Modern, minimal web interface for users

**Features:**
- **Modern Design:** Gradient purple/blue background
- **Smooth Animations:** Slide-up, fade-in effects
- **File Upload:** Drag-and-drop area with button
- **Image Preview:** Shows uploaded image before submission
- **Results Display:** Clean, organized results showing:
  - Species name
  - Scientific name (italicized)
  - Type
  - Habitat
  - Confidence score (highlighted)
- **Loading States:** Shows "Analyzing..." during processing
- **Error Handling:** User-friendly error messages

**JavaScript Functions:**
- `fileInput.addEventListener('change')` - Shows preview when file selected
- `form.addEventListener('submit')` - Sends image to backend via Fetch API
- Displays results or error messages

**Backend Communication:**
- POST request to `http://localhost:8000/upload`
- Sends FormData with image file
- Receives JSON response
- Updates UI with results

---

## 🚀 Setup & Installation

- **Prerequisites:**
  - Windows 10/11 with PowerShell
  - Python 3.10, 3.11, or 3.12 (NOT 3.13 - CLIP not compatible)
  - pip package manager
  - [Ollama](https://ollama.com/download) installed and service listening on `127.0.0.1:11434`
- Internet connection (pulling Llama 3.2 weights + Python deps)

### **Step-by-Step Installation:**

1. **Start/Verify Ollama**
   ```powershell
   ollama serve               # skip if service already running
   ollama pull llama3.2:3b    # default fast model (~2GB download)
   # optional richer reasoning:
   ollama pull llama3.1:8b
   ```

2. **Navigate & Activate Virtual Environment**
   ```powershell
   cd "C:\Amogh\College Works\mini project\1"
   .\agentic-venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```powershell
   pip install -r requirements.txt
   pip install git+https://github.com/openai/CLIP.git
   ```

4. **Refresh Dataset Embeddings (run whenever folders change)**
   ```powershell
   python extract_dataset_features.py
   ```
   - Processes every species subfolder (including jellyfish, octopus, sea turtle)
   - Writes updated vectors to `species_vectors.pkl`

5. **Launch FastAPI Backend**
   ```powershell
   uvicorn main:app --reload
   ```
   - LLM controller (Ollama) handles reasoning; deterministic agent acts as fallback.

6. **Open Frontend**
   - Open `frontend/index.html` in a browser, or
   - Hit `http://localhost:8000/docs` to test the API

---

## 🔄 How It Works (End-to-End)

### **User Journey:**

1. **User opens `frontend/index.html`**
   - Sees modern gradient interface

2. **User selects an image file**
   - JavaScript shows preview

3. **User clicks "Identify Species"**
   - JavaScript sends POST request to `http://localhost:8000/upload`
   - Image file sent as FormData

4. **FastAPI receives request**
   - `main.py` `/upload` endpoint called
   - Reads image bytes from uploaded file

5. **Agent processes image (Agentic AI Pipeline):**
   - **STEP 1: PLAN** - Analyzes image, chooses strategy
   - **STEP 2: EXECUTE** - Extracts CLIP features, uses Tool 1
   - **STEP 3: REFLECT** - Evaluates results, decides next action
   - **STEP 4: ADAPT** - If needed, uses Tool 2 & 3
   - **STEP 5: VALIDATE** - Self-validates result
   - **STEP 6: DECIDE** - Accepts or rejects
   - **STEP 7: EXPLAIN** - Returns result with reasoning chain

6. **Response sent to frontend**
   - JSON with species, confidence, metadata, reasoning chain

7. **Frontend displays results**
   - Updates UI with species name, scientific name, type, habitat, confidence

### **Technical Flow:**

```
Image Upload (bytes)
    ↓
AGENTIC STEP 1: PLAN
    ↓ Agent analyzes image → chooses strategy
    ↓
AGENTIC STEP 2: EXECUTE
    ↓ CLIP Feature Extraction (512-dim vector)
    ↓ Tool 1: Exact Match (compare to all dataset images)
    ↓
AGENTIC STEP 3: REFLECT
    ↓ Agent evaluates confidence
    ↓ Decides: Accept / Validate / Reject
    ↓
AGENTIC STEP 4: ADAPT (if moderate confidence)
    ↓ Tool 2: Type Filtering
    ↓ Tool 3: Confidence Boost
    ↓
AGENTIC STEP 5: VALIDATE
    ↓ Agent checks logical consistency
    ↓
AGENTIC STEP 6: DECIDE
    ↓ Accept or Reject
    ↓
Return JSON Response
```

---

## ✨ Key Features

### **1. TRUE Agentic AI Architecture**
- Autonomous planning and decision-making
- Self-reflection and evaluation
- Self-validation
- Adaptive workflow
- Tool selection
- Transparent reasoning

### **2. Image-to-Image Matching**
- Direct comparison to dataset images
- Uses CLIP's powerful vision understanding
- Cosine similarity for ranking

### **3. Explainable Results**
- Shows reasoning chain
- Displays confidence scores
- Transparent decision-making

### **4. Fast Inference**
- Pre-computed features (no need to process dataset on every request)
- Efficient vector comparison
- Real-time responses

### **5. Modern UI**
- Beautiful gradient design
- Smooth animations
- Clean, minimal interface
- Responsive layout

### **6. Error Handling**
- Handles missing files gracefully
- Validates image formats
- Provides user-friendly error messages
- Validates feature vectors (no NaN/inf)

---

## 🔧 Technical Implementation Details

### **CLIP Model Details:**
- **Model:** ViT-B/32 (Vision Transformer Base, 32x32 patch size)
- **Feature Dimension:** 512
- **Input Size:** 224×224 pixels
- **Preprocessing:** Normalization, resizing, tensor conversion

### **Similarity Metric:**
- **Cosine Similarity:** `similarity = dot(a, b) / (||a|| × ||b||)`
- Range: -1 to 1 (but normalized vectors give 0 to 1)
- 1.0 = identical, 0.0 = completely different

### **Feature Vector Storage:**
- **Format:** Pickle (Python serialization)
- **Structure:** Nested dictionary
- **Size:** ~512 floats per image (2KB per vector)
- **Total:** ~36MB for 18,000 images

### **Performance:**
- **Feature Extraction:** ~0.1-0.5 seconds per image (CPU)
- **Comparison:** ~0.01 seconds (vectorized operations)
- **Total Response Time:** ~0.5-1 second per request

### **Scalability:**
- Can handle thousands of dataset images
- Linear time complexity: O(n) where n = number of dataset images
- Memory efficient (only stores feature vectors, not images)

### **Agentic AI Features:**
- **Planning:** O(1) - analyzes image properties
- **Reflection:** O(1) - evaluates confidence
- **Adaptation:** O(k) where k = number of tools used
- **Validation:** O(1) - checks consistency
- **Total:** O(n) where n = dataset size

---

## 📊 Dataset Information

### **Current Species:**
1. Black Sea Sprat
2. Gilt-Head Bream
3. Hourse Mackerel
4. Red Mullet
5. Red Sea Bream
6. Sea Bass
7. Shrimp
8. Striped Red Mullet
9. Trout
10. Octopus
11. Sea Turtle
12-17. Jellyfish variants (barrel, blue, compass, lion's mane, mauve stinger, moon)

### **Dataset Structure:**
- Each species (including new jellyfish classes, octopus, sea turtle) has its own subfolder
- Script recursively searches for image files
- Supports: .jpg, .jpeg, .png, .bmp, .gif, .tiff, .webp
- **Total:** 20+ species, tens of thousands of images (recall to rerun `extract_dataset_features.py` whenever folders change)

---

## 🎓 For College Presentation/Viva

### **What to Emphasize:**

1. **TRUE Agentic AI:**
   - Not just a pipeline - demonstrates autonomous decision-making
   - Planning, reflection, validation, adaptation
   - Transparent reasoning process

2. **Technical Innovation:**
   - Uses state-of-the-art CLIP model
   - Efficient pre-computation strategy
   - Real-time image matching
   - Adaptive workflow

3. **Practical Application:**
   - Can identify 9+ aquatic species
   - Useful for marine biology, fisheries, research
   - Extensible to more species

4. **Code Quality:**
   - Modular architecture
   - Clean separation of concerns
   - Well-documented
   - Modern UI design

### **Potential Questions & Answers:**

**Q: Why use CLIP instead of training a CNN?**
A: CLIP provides universal visual understanding without needing labeled training data. It can match images based on visual similarity, making it perfect for our agentic pipeline where we compare to example images.

**Q: How does the agentic AI differ from a simple classifier?**
A: A classifier just outputs a label. Our agentic system: (1) plans strategy, (2) extracts features, (3) compares to database, (4) reflects on results, (5) adapts workflow, (6) validates result, (7) explains its reasoning. It's transparent and explainable.

**Q: What if a species isn't in the database?**
A: The system will still return the closest match, but confidence will be lower. The agent applies a confidence threshold (30%) and will return "Unknown Species" if confidence is too low.

**Q: Can this scale to more species?**
A: Yes! Just add more folders to the dataset and run `extract_dataset_features.py` again. The system is designed to handle hundreds of species.

**Q: Why pre-compute features?**
A: Processing images with CLIP takes time. By pre-computing, we only do it once. During inference, we just compare vectors (very fast).

**Q: What makes it "agentic"?**
A: The agent makes autonomous decisions at every step: plans strategy, reflects on results, adapts workflow, validates decisions. It's not a fixed pipeline - it reasons and adapts.

---

## 🔮 Future Enhancements

1. **Add more species** - Expand dataset
2. **Image-to-text matching** - Use CLIP's text encoder for text-based queries
3. **Batch processing** - Handle multiple images at once
4. **Database integration** - Store results in SQL database
5. **User authentication** - Track user uploads
6. **Model fine-tuning** - Fine-tune CLIP on aquatic species for better accuracy
7. **Web deployment** - Deploy to cloud (Heroku, AWS, etc.)
8. **Mobile app** - Create mobile interface

---

## 📝 Summary

This project implements a **complete TRUE Agentic AI system** for aquatic animal identification. It uses:
- **CLIP** for visual understanding
- **FastAPI** for backend API
- **Agentic reasoning** for autonomous decision-making
- **Image-to-image matching** for accurate results
- **Modern UI** for user experience

The system is **production-ready**, **modular**, and **easily extensible**. It demonstrates modern AI practices with explainability and transparency, making it perfect for academic presentations and real-world applications.

---

**End of Documentation**
