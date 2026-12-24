# herb-ai/src/rag/know_gen.py
import os
import sys
import re
import json
import requests
from dotenv import load_dotenv
from google import genai
from huggingface_hub import InferenceClient
from openai import OpenAI

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

load_dotenv()

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../"))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

KNOWLEDGE_BASE_DIR = os.path.abspath(
    os.path.join(PROJECT_ROOT, "../data/knowledge_base")
)
os.makedirs(KNOWLEDGE_BASE_DIR, exist_ok=True)


class AutoKnowledgeGenerator:
    def __init__(self):
        self.kb_dir = KNOWLEDGE_BASE_DIR
        self.token = os.getenv("HF_TOKEN")
        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        self.gemini_client = (
            genai.Client(api_key=self.gemini_api_key) if self.gemini_api_key else None
        )

        self.openai_client = (
            OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            if os.getenv("OPENAI_API_KEY")
            else None
        )
        self.groq_client = (
            OpenAI(
                api_key=os.getenv("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1",
            )
            if os.getenv("GROQ_API_KEY")
            else None
        )

        self.cloud_models = [
            "meta-llama/Llama-3.2-1B-Instruct",
            "microsoft/Phi-3-mini-4k-instruct",
            "Qwen/Qwen2.5-1.5B-Instruct",
        ]

    def generate_profile_if_new(self, plant_name: str) -> bool:
        """Generates a text profile for discovered herbs cascading through models."""

        if "unidentified" in plant_name.lower() or "anomaly" in plant_name.lower():
            print(f"🚫 Skipping profile generation for invalid edge case: {plant_name}")
            return False

        os.makedirs(self.kb_dir, exist_ok=True)
        file_filename = f"{plant_name.lower().replace(' ', '_')}.txt"
        target_path = os.path.join(self.kb_dir, file_filename)

        if os.path.exists(target_path):
            print(
                f"[{plant_name}] Profile already exists at '{target_path}'. Skipping."
            )
            return False

        print(f"New plant discovered: '{plant_name}'! Generating profile...")

        prompt = (
            f"You are a master clinical botanist. Write a highly structured, accurate textbook profile for the medicinal substance: {plant_name}.\n"
            f"CRITICAL RULES:\n"
            f"1. Treat this as a clinical botanical, TCM(Traditional Chinese Medicine) herb, supplement, or pharmaceutical medication. Include active ingredients, standard uses, and major herb-drug interactions. Add a brief educational-only disclaimer.\n"
            f"2. Focus EXCLUSIVELY on its medicinal effects, active chemical compounds, and traditional biological properties.\n"
            f"3. DO NOT describe it as a medical condition.\n"
            f"4. Format the output with clear Markdown tables.\n"
            f"5. AT THE VERY END OF YOUR RESPONSE, you MUST include a strict JSON array wrapped in ```json ... ``` that maps 3 to 5 key relationships for a Knowledge Graph.\n"
            f"Example JSON format:\n"
            f"```json\n"
            f'[\n  {{"source": "{plant_name}", "target": "Inflammation", "label": "reduces"}},\n'
            f'  {{"source": "{plant_name}", "target": "Chlorophyll", "label": "contains"}}\n]\n'
            f"```\n"
        )

        # 1. PRIMARY TIER: Gemini API Cascade
        if self.gemini_client:
            active_gemini_models = [
                "gemini-3.6-flash",
                "gemini-3.5-flash",
                "gemini-3.1-flash-lite",
                "gemini-2.5-flash",
            ]

            for gemini_model in active_gemini_models:
                try:
                    print(f"⚡ Attempting generation with {gemini_model}...")
                    response = self.gemini_client.models.generate_content(
                        model=gemini_model, contents=prompt
                    )
                    response_text = response.text.strip()

                    if self._save_profile_and_graph(response_text, target_path):
                        print(f"✅ Successfully saved profile & JSON via Gemini: {target_path}")
                        return True
                except Exception as e:
                    print(f"⚠️ {gemini_model} failed: {e}. Trying next...")

        if self.groq_client or self.openai_client:
            client_to_use = self.groq_client or self.openai_client
            model_to_use = (
                "openai/gpt-oss-120b" if self.groq_client else "gpt-4o-mini"
            )

            try:
                print(f"☁️ Attempting generation with {model_to_use}...")
                response = client_to_use.chat.completions.create(
                    model=model_to_use,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=1024,
                    temperature=0.3,
                )
                response_text = response.choices[0].message.content.strip()

                json_match = re.search(
                    r"```json\s*(\[.*?\])\s*```", response_text, re.DOTALL
                )
                extracted_json = []
                if json_match:
                    try:
                        extracted_json = json.loads(json_match.group(1))
                        # Strip the JSON out of the textbook so the RAG context stays clean
                        response_text = response_text.replace(
                            json_match.group(0), ""
                        ).strip()
                    except Exception as e:
                        print(f"⚠️ Failed to parse extracted JSON: {e}")

                if response_text:
                    # Save the textbook text
                    with open(target_path, "w", encoding="utf-8") as f:
                        f.write(response_text)

                    # Save the graph relationships side-by-side!
                    json_path = target_path.replace(".txt", ".json")
                    with open(json_path, "w", encoding="utf-8") as jf:
                        json.dump(extracted_json, jf)

                    print(f"✅ Successfully saved profile via Gemini: {target_path}")
                    return True
            except Exception as e:
                print(f"⚠️ OpenAI/Groq failed: {e}. Trying HF next...")

        # 2. SECOND TIER: Hugging Face Inference API
        messages = [{"role": "user", "content": prompt}]
        client = InferenceClient(token=self.token)

        for model_name in self.cloud_models:
            try:
                print(f"☁️ Attempting HF generation with: {model_name}...")
                completion = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    max_tokens=512,
                )

                response_text = completion.choices[0].message.content.strip()

                if response_text:
                    with open(target_path, "w", encoding="utf-8") as f:
                        f.write(response_text)
                    print(f"✅ Successfully saved profile via HF: {target_path}")
                    return True

            except Exception as e:
                print(f"⚠️ {model_name} failed: {e}. Trying next...")

        # 3. FALLBACK TIER: Local Ollama CPU
        print("🚨 Remote APIs failed. Falling back to local Ollama...")
        return self.run_local_ollama_fallback(prompt, target_path)

    def run_local_ollama_fallback(self, prompt: str, target_path: str) -> bool:
        try:
            payload = {
                "model": "llama3.2",
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": 512, "temperature": 0.3},
            }
            response = requests.post(
                "http://localhost:11434/api/generate", json=payload
            )
            response.raise_for_status()

            response_text = response.json().get("response", "").strip()
            if response_text:
                with open(target_path, "w", encoding="utf-8") as f:
                    f.write(response_text)
                print(f"✅ Saved profile via local Ollama: {target_path}")
                return True
        except Exception as e:
            print(f"❌ Local generation failed: {e}")

        return False

    def _save_profile_and_graph(self, response_text: str, target_path: str) -> bool:
        json_match = re.search(r"```json\s*(\[.*?\])\s*```", response_text, re.DOTALL)
        extracted_json = []
        if json_match:
            try:
                extracted_json = json.loads(json_match.group(1))
                response_text = response_text.replace(json_match.group(0), "").strip()
            except Exception as e:
                print(f"⚠️ Failed to parse extracted JSON: {e}")

        if not response_text:
            return False

        with open(target_path, "w", encoding="utf-8") as f:
            f.write(response_text)

        json_path = target_path.replace(".txt", ".json")
        with open(json_path, "w", encoding="utf-8") as jf:
            json.dump(extracted_json, jf)

        return True
