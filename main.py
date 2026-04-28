from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import logging

from agent import AquaticSpeciesAgent
from agentic_controller import LLMAgenticController

app = FastAPI(
    title="Aquatic Animal Identifier",
    description="API to identify aquatic animal species from images using agentic multi-step reasoning.",
    version="1.0.0"
)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("aquatic_species")

# Allow CORS (for frontend demo, allow all)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

legacy_agent = AquaticSpeciesAgent()
llm_controller = LLMAgenticController()

@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        try:
            result = llm_controller.run(image_bytes=image_bytes)
        except Exception as llm_error:
            logger.warning(f"LLM agent failed ({llm_error}); using deterministic pipeline.")
            result = legacy_agent.identify_species(image_bytes=image_bytes)
            result["explanation"] += " | LLM controller unavailable, fallback result."
        return JSONResponse(result)
    except Exception as e:
        logger.error(f"Error during classification: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
