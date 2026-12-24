import json
import os
import re
import sys

import httpx
from dotenv import load_dotenv
from google import genai
from openai import OpenAI
from sentence_transformers import SentenceTransformer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from database.db_manager import (
    get_cached_response,
    query_knowledge_vector,
    save_to_cache,
)
from frontend.src.rag.know_gen import AutoKnowledgeGenerator
from frontend.src.rag.vector_store import LocalVectorStoreEngine

load_dotenv()


class BotanicalQueryEngine:
    def __init__(self) -> None:
        self.chat_history = {}

        self.gemini_client = (
            genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
            if os.getenv("GEMINI_API_KEY")
            else None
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
        self.openrouter_client = (
            OpenAI(
                api_key=os.getenv("OPENROUTER_API_KEY"),
                base_url="https://openrouter.ai/api/v1",
            )
            if os.getenv("OPENROUTER_API_KEY")
            else None
        )

        print("⚡ [QUERY ENGINE] Loading SentenceTransformer embedding model...")
        self.model = SentenceTransformer("all-mpnet-base-v2")

    def clear_history(self, session_id: str):
        """Wipes the short-term chat memory for a specific user session."""
        self.chat_history[session_id] = []

    def _get_unified_session_context(self, session_id: str = "default_session") -> str:
        summary = "ACTIVE SESSION TELEMETRY & MULTIMODAL SNAPSHOT SUMMARY:\n"
        has_context = False
        try:
            from database.db_manager import get_conn

            conn = get_conn()
            cursor = conn.cursor()
            cursor.execute(
                """
                    SELECT p.species_name, COUNT(t.id), MAX(t.confidence_score)
                    FROM plants p
                    JOIN telemetry t ON p.id = t.plant_id
                    WHERE t.session_id = %s
                    GROUP BY p.species_name
                    ORDER BY MAX(t.id) DESC
                """,
                (session_id,),
            )
            rows = cursor.fetchall()
            conn.close()

            if rows:
                summary += (
                    "🎥 [SESSION TELEMETRY RECORDS] (Ordered newest to oldest):\n"
                )
                for i, row in enumerate(rows):
                    label = "[MOST RECENTLY SCANNED] " if i == 0 else ""
                    summary += f"- {label}Logged class '{row[0]}' across {row[1]} moving video frames (Max Confidence: {row[2]:.2f}).\n"
                has_context = True
        except Exception:
            pass

        if not has_context:
            return "No recent video telemetry scans or photograph uploads have been captured in this current interface session."
        return summary

    def _ensure_knowledge_exists(self, user_query: str, session_id: str):
        try:
            from database.db_manager import get_conn

            conn = get_conn()
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT p.species_name 
                FROM plants p 
                JOIN telemetry t ON p.id = t.plant_id 
                WHERE t.session_id = %s 
                GROUP BY p.species_name 
                ORDER BY MAX(t.id) DESC
                """,
                (session_id,),
            )
            rows = cursor.fetchall()
            conn.close()

            rebuild_needed = False
            kg = AutoKnowledgeGenerator()
            plants_to_generate = []

            for row in rows:
                if row[0].lower() in user_query.lower():
                    plants_to_generate.append(row[0])

            if not plants_to_generate and rows:
                plants_to_generate = [row[0] for row in rows[:1]]

            for plant_name in plants_to_generate:
                if kg.generate_profile_if_new(plant_name):
                    print(f"📝 Just-In-Time knowledge synced for: {plant_name}")
                    rebuild_needed = True

            if rebuild_needed:
                LocalVectorStoreEngine().build_vector_store()

        except Exception as e:
            print(f"⚠️ JIT Generation failed: {e}")

    def _get_query_embedding_with_retry(self, text: str) -> list[float]:
        try:
            return self.model.encode(text).tolist()
        except Exception as e:
            print(f"Embedding error: {e}")
            return []

    def query_botanical_knowledge(
        self, user_query: str, session_id: str = "default_session", n_results: int = 6
    ) -> str:
        try:
            if session_id not in self.chat_history:
                self.chat_history[session_id] = []

            self._ensure_knowledge_exists(user_query, session_id)
            self.chat_history[session_id].append(f"User: {user_query}")

            session_context = self._get_unified_session_context(session_id=session_id)
            query_vector = self._get_query_embedding_with_retry(user_query)

            search_results = query_knowledge_vector(query_vector, limit=n_results)
            if search_results:
                retrieved_context = "\n---\n".join([row[0] for row in search_results])
            else:
                retrieved_context = "No relevant textbook data found."

            retrieved_context = re.sub(
                r"```json\s*\[.*?\]\s*```", "", retrieved_context, flags=re.DOTALL
            ).strip()

            history_str = "\n".join(self.chat_history[session_id][-4:])

            prompt = (
                "You are Herb-AI, an expert medical botanical vision agent. Answer the user's question conversationally.\n"
                "CRITICAL RULES:\n"
                "1. STRICTLY base your answer on the [Clinical Data] and [Vision Telemetry] blocks below.\n"
                "2. NEVER invent, hallucinate, or suggest plants that are not explicitly listed in the [Vision Telemetry] block. If asked what else you saw, ONLY list the exact plants from the telemetry.\n"
                "3. DO NOT echo or repeat the raw context block headers. Synthesize the answer naturally.\n"
                "4. If the user uses pronouns like 'it' or 'this', they are referring to the [MOST RECENTLY SCANNED] plant in the Vision Telemetry.\n"
                "5. Format your response beautifully using Markdown. Use tables, bolding, and bullet points where appropriate.\n\n"
                f"[Vision Telemetry]\n{session_context}\n\n"
                f"[Clinical Data]\n{retrieved_context}\n\n"
                f"[Conversation History]\n{history_str}\n\n"
                f"User Question: {user_query}\n"
                "Herb-AI Answer:"
            )

            if self.gemini_client:
                try:
                    print("⚡ [LLM] Attempting Gemini (gemini-3.5-flash)...")
                    response = self.gemini_client.models.generate_content(
                        model="gemini-3.5-flash", contents=prompt
                    )
                    answer = response.text.strip()
                    self.chat_history[session_id].append(f"Herb-AI: {answer}")
                    save_to_cache(user_query, answer)
                    return answer
                except Exception as e:
                    print(f"⚠️ Gemini RAG failed: {e}. Falling back to Groq...")

            if self.groq_client or self.openai_client:
                client_to_use = self.groq_client or self.openai_client
                model_to_use = (
                    "openai/gpt-oss-20b" if self.groq_client else "gpt-4o-mini"
                )
                provider_name = "Groq" if self.groq_client else "OpenAI"
                try:
                    print(f"🚀 [LLM] Triggering {provider_name} ({model_to_use})...")
                    response = client_to_use.chat.completions.create(
                        model=model_to_use,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.3,
                    )
                    answer = response.choices[0].message.content.strip()
                    self.chat_history[session_id].append(f"Herb-AI: {answer}")
                    save_to_cache(user_query, answer)
                    return answer
                except Exception as e:
                    print(
                        f"⚠️ {provider_name} failed: {e}. Falling back to OpenRouter..."
                    )

            if self.openrouter_client:
                try:
                    print("☁️ [LLM] Falling back to OpenRouter (openrouter/free)...")
                    response = self.openrouter_client.chat.completions.create(
                        model="openrouter/free",
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.3,
                    )
                    answer = response.choices[0].message.content.strip()
                    self.chat_history[session_id].append(f"Herb-AI: {answer}")
                    save_to_cache(user_query, answer)
                    return answer
                except Exception as e:
                    print(f"⚠️ OpenRouter failed: {e}. Falling back to Ollama...")

            print("🐢 [LLM] Falling back to local Ollama (llama3.2)...")
            ollama_url = "http://localhost:11434/api/chat"
            payload = {
                "model": "llama3.2",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are Herb-AI, an expert medical botanical vision agent. "
                            "Answer strictly using the provided Vision Telemetry and Clinical Data. "
                            "Never invent plants, never output JSON, and never repeat prompt headers."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Vision Telemetry:\n{session_context}\n\n"
                            f"Clinical Data:\n{retrieved_context}\n\n"
                            f"Question: {user_query}"
                        ),
                    },
                ],
                "stream": False,
                "options": {"temperature": 0.3},
            }
            with httpx.Client() as client:
                response = client.post(ollama_url, json=payload, timeout=900.0)
                if response.status_code == 200:
                    answer = (
                        response.json().get("message", {}).get("content", "").strip()
                    )
                    self.chat_history[session_id].append(f"Herb-AI: {answer}")
                    save_to_cache(user_query, answer)
                    return answer
                else:
                    return f"Ollama Error: Status {response.status_code}"

        except Exception as e:
            return f"Query Engine failure: {e}"

    def stream_botanical_knowledge(
        self, user_query: str, session_id: str = "default_session", n_results: int = 6
    ):
        yield "📡 *[System: Syncing clinical database & checking cloud vectors...]*\n\n"

        if session_id not in self.chat_history:
            self.chat_history[session_id] = []

        self._ensure_knowledge_exists(user_query, session_id)
        self.chat_history[session_id].append(f"User: {user_query}")

        session_context = self._get_unified_session_context(session_id=session_id)
        query_vector = self._get_query_embedding_with_retry(user_query)

        search_results = query_knowledge_vector(query_vector, limit=n_results)
        if search_results:
            retrieved_context = "\n---\n".join([row[0] for row in search_results])
        else:
            retrieved_context = "No relevant textbook data found."

        retrieved_context = re.sub(
            r"```json\s*\[.*?\]\s*```", "", retrieved_context, flags=re.DOTALL
        ).strip()

        history_str = "\n".join(self.chat_history[session_id][-4:])

        prompt = (
            "You are Herb-AI, an expert medical botanical vision agent. Answer the user's question conversationally.\n"
            "CRITICAL RULES:\n"
            "1. STRICTLY base your answer on the [Clinical Data] and [Vision Telemetry] blocks below.\n"
            "2. NEVER invent, hallucinate, or suggest plants that are not explicitly listed in the [Vision Telemetry] block. If asked what else you saw, ONLY list the exact plants from the telemetry.\n"
            "3. DO NOT echo or repeat the raw context block headers. Synthesize the answer naturally.\n"
            "4. If the user uses pronouns like 'it' or 'this', they are referring to the [MOST RECENTLY SCANNED] plant in the Vision Telemetry.\n"
            "5. Format your response beautifully using Markdown. Use tables, bolding, and bullet points where appropriate.\n\n"
            f"[Vision Telemetry]\n{session_context}\n\n"
            f"[Clinical Data]\n{retrieved_context}\n\n"
            f"[Conversation History]\n{history_str}\n\n"
            f"User Question: {user_query}\n"
            "Herb-AI Answer:"
        )

        full_answer = ""

        if self.gemini_client:
            try:
                print("⚡ [LLM] Attempting Gemini (gemini-3.5-flash)...")
                response = self.gemini_client.models.generate_content_stream(
                    model="gemini-3.5-flash", contents=prompt
                )
                for chunk in response:
                    if chunk.text:
                        full_answer += chunk.text
                        yield chunk.text
                self.chat_history[session_id].append(f"Herb-AI: {full_answer}")
                save_to_cache(user_query, full_answer)
                return
            except Exception as e:
                print(f"⚠️ Gemini stream failed: {e}. Falling back to Groq...")

        if self.groq_client or self.openai_client:
            client_to_use = self.groq_client or self.openai_client
            model_to_use = "openai/gpt-oss-120b" if self.groq_client else "gpt-4o-mini"
            provider_name = "Groq" if self.groq_client else "OpenAI"
            try:
                print(f"🚀 [LLM] Triggering {provider_name} ({model_to_use})...")
                response_stream = client_to_use.chat.completions.create(
                    model=model_to_use,
                    messages=[{"role": "user", "content": prompt}],
                    stream=True,
                    temperature=0.3,
                )
                for chunk in response_stream:
                    if chunk.choices[0].delta.content:
                        text_chunk = chunk.choices[0].delta.content
                        full_answer += text_chunk
                        yield text_chunk
                self.chat_history[session_id].append(f"Herb-AI: {full_answer}")
                save_to_cache(user_query, full_answer)
                return
            except Exception as e:
                print(
                    f"⚠️ {provider_name} stream failed: {e}. Falling back to OpenRouter..."
                )

        if self.openrouter_client:
            try:
                print("☁️ [LLM] Falling back to OpenRouter (openrouter/free)...")
                response_stream = self.openrouter_client.chat.completions.create(
                    model="openrouter/free",
                    messages=[{"role": "user", "content": prompt}],
                    stream=True,
                    temperature=0.3,
                )
                for chunk in response_stream:
                    if chunk.choices[0].delta.content:
                        text_chunk = chunk.choices[0].delta.content
                        full_answer += text_chunk
                        yield text_chunk
                self.chat_history[session_id].append(f"Herb-AI: {full_answer}")
                save_to_cache(user_query, full_answer)
                return
            except Exception as e:
                print(f"⚠️ OpenRouter stream failed: {e}. Falling back to Ollama...")

        print("🐢 [LLM] Falling back to local Ollama (llama3.2)...")
        ollama_url = "http://localhost:11434/api/chat"
        payload = {
            "model": "llama3.2",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are Herb-AI, an expert medical botanical vision agent. "
                        "Answer strictly using the provided Vision Telemetry and Clinical Data. "
                        "Never invent plants, never output JSON, and never repeat prompt headers."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Vision Telemetry:\n{session_context}\n\n"
                        f"Clinical Data:\n{retrieved_context}\n\n"
                        f"Question: {user_query}"
                    ),
                },
            ],
            "stream": True,
            "options": {"temperature": 0.3},
        }
        with httpx.Client() as client:
            with client.stream(
                "POST", ollama_url, json=payload, timeout=300.0
            ) as response:
                for line in response.iter_lines():
                    if line:
                        data = json.loads(line)
                        chunk_text = data.get("message", {}).get("content", "")
                        full_answer += chunk_text
                        yield chunk_text

        self.chat_history[session_id].append(f"Herb-AI: {full_answer}")
        save_to_cache(user_query, full_answer)
