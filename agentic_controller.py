import json
import logging
import re
from typing import Any, Dict, List, Optional

from agent_tools import AgentToolset
from llm_client import ask_llama


LOGGER = logging.getLogger("aquatic_species.agentic_controller")


SYSTEM_PROMPT = """You are an aquatic-species analyst with access to specialized tools.

TOOLS:
1. extract_clip_features -> pass {"image_ref": "query_image"}
2. retrieve_similar_species -> pass {"vector_id": "...", "top_k": 5}
3. get_species_metadata -> pass {"species": "Sea Turtle"}

FORMAT:
Thought: describe reasoning
Action: <tool_name>   # ONLY if you need a tool call
ActionInput: { ...json... }

After receiving the last observation, reply with:
FinalAnswer: { "species": "...", "confidence": 88.5, "scientific_name": "...", "habitat": "...", "type": "...", "explanation": "..."}

Keep JSON valid. Confidence is 0-100. Use the provided metadata fields if available."""


class LLMAgenticController:
    def __init__(self, model: str = "llama3.2:3b", max_steps: int = 6):
        self.model = model
        self.max_steps = max_steps
        self.toolset = AgentToolset()

    def run(self, image_bytes: bytes) -> Dict[str, Any]:
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Identify the aquatic species in the provided image. "
                    "Refer to it as 'query_image' when using tools."
                ),
            },
        ]

        reasoning_trace: List[str] = []
        context = {"query_image": image_bytes, "vector_id": None}

        for step in range(self.max_steps):
            response = ask_llama(messages, model=self.model)
            content = response["message"]["content"]
            reasoning_trace.append(content.strip())
            messages.append({"role": "assistant", "content": content})

            action = self._parse_action(content)
            if action:
                observation = self._execute_action(action, context)
                messages.append({"role": "user", "content": f"Observation: {json.dumps(observation)}"})
                continue

            final_answer = self._parse_final_answer(content)
            if final_answer:
                final_answer["reasoning_chain"] = reasoning_trace
                return final_answer

        raise RuntimeError("LLM agent exceeded max steps without final answer.")

    def _execute_action(self, action: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        name = action["name"]
        params = action.get("params", {})

        if name == "extract_clip_features":
            result = self.toolset.extract_clip_features(context["query_image"])
            context["vector_id"] = result["vector_id"]
            return result

        if name == "retrieve_similar_species":
            vector_id = params.get("vector_id") or context.get("vector_id")
            top_k = params.get("top_k", 5)
            if not vector_id:
                raise ValueError("retrieve_similar_species requires a vector_id.")
            return self.toolset.retrieve_similar_species(vector_id, top_k=top_k)

        if name == "get_species_metadata":
            species = params.get("species")
            if not species:
                raise ValueError("get_species_metadata requires 'species' in ActionInput.")
            return self.toolset.get_species_metadata(species)

        raise ValueError(f"Unknown tool requested: {name}")

    @staticmethod
    def _parse_action(text: str) -> Optional[Dict[str, Any]]:
        action_match = re.search(r"Action:\s*(\w+)", text)
        if not action_match:
            return None
        name = action_match.group(1).strip()

        input_match = re.search(r"ActionInput:\s*(\{.*\})", text, re.DOTALL)
        params: Dict[str, Any] = {}
        if input_match:
            raw = input_match.group(1)
            try:
                params = json.loads(raw)
            except json.JSONDecodeError:
                LOGGER.warning("Failed to parse ActionInput JSON: %s", raw)
        return {"name": name, "params": params}

    @staticmethod
    def _parse_final_answer(text: str) -> Optional[Dict[str, Any]]:
        final_match = re.search(r"FinalAnswer:\s*(\{.*\})", text, re.DOTALL)
        if not final_match:
            return None
        raw = final_match.group(1)
        try:
            result = json.loads(raw)
            # Ensure required fields exist
            defaults = {
                "species": "Unknown",
                "scientific_name": "",
                "habitat": "",
                "type": "unknown",
                "confidence": 0.0,
                "explanation": "",
            }
            for key, value in defaults.items():
                result.setdefault(key, value)
            return result
        except json.JSONDecodeError:
            LOGGER.error("Failed to parse FinalAnswer JSON: %s", raw)
            return None

