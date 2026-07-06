
# from fastapi import FastAPI, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel
# from typing import List, Dict
# import time

# # Import all functions from step5_rag_generate.py
# from step5_rag_generate import (
#     generate_answer,
#     get_embedder,
#     get_client,
#     load_dataset,
#     LLM_MODEL
# )

# # ================= FASTAPI APP =================
# app = FastAPI(title="🇳🇵 Nepali Legal API")

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # ================= DATA MODELS =================
# class QueryRequest(BaseModel):
#     question: str
#     domain: str = "citizenship"  # "citizenship" or "traffic"

# class SourceInfo(BaseModel):
#     section: str
#     score: float
#     text_preview: str

# class QueryResponse(BaseModel):
#     answer: str
#     confidence: float
#     sources: List[SourceInfo]
#     response_time: float
#     domain: str

# # ================= API ENDPOINTS =================
# @app.on_event("startup")
# async def startup_event():
#     """Preload resources on startup"""
#     print("\n" + "="*70)
#     print("🚀 Starting Nepali Legal API...")
#     print("="*70)
#     print(f"🤖 Using LLM Model: {LLM_MODEL}")
    
#     # Preload models
#     get_embedder()
#     get_client()
    
#     # Preload citizenship dataset
#     try:
#         load_dataset("citizenship", hybrid=True)
#         print("✅ Citizenship dataset preloaded")
#     except Exception as e:
#         print(f"⚠️ Could not preload citizenship: {e}")
    
#     print("="*70)
#     print("✅ API Server Ready!")
#     print("📍 Docs: http://localhost:8000/docs")
#     print("="*70 + "\n")

# @app.post("/ask", response_model=QueryResponse)
# async def ask_question(request: QueryRequest):
#     """Main question answering endpoint"""
#     start_time = time.time()
    
#     try:
#         # Validate domain
#         if request.domain not in ["citizenship", "traffic"]:
#             raise HTTPException(
#                 status_code=400, 
#                 detail="Domain must be 'citizenship' or 'traffic'"
#             )
        
#         # Generate answer using step5_rag_generate.py functions
#         answer, confidence, contexts, scores = generate_answer(
#             request.question, 
#             request.domain, 
#             use_hybrid=True
#         )
        
#         # Build sources list
#         sources = []
#         for ctx, score in zip(contexts, scores):
#             sources.append(SourceInfo(
#                 section=ctx['metadata']['section_no'],
#                 score=float(score),
#                 text_preview=ctx['text'][:200] + "..." if len(ctx['text']) > 200 else ctx['text']
#             ))
        
#         response_time = round(time.time() - start_time, 2)
        
#         return QueryResponse(
#             answer=answer,
#             confidence=float(confidence),
#             sources=sources,
#             response_time=response_time,
#             domain=request.domain
#         )

#     except FileNotFoundError as e:
#         raise HTTPException(status_code=404, detail=str(e))
#     except Exception as e:
#         print(f"❌ Error: {e}")
#         raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")

# @app.get("/health")
# async def health_check():
#     """Health check endpoint"""
#     from step5_rag_generate import CACHE
    
#     return {
#         "status": "healthy",
#         "llm_model": LLM_MODEL,
#         "embedder_loaded": CACHE['embedder'] is not None,
#         "ollama_connected": CACHE['client'] is not None,
#         "datasets_loaded": list(CACHE['datasets'].keys())
#     }

# @app.get("/")
# async def root():
#     """Root endpoint"""
#     return {
#         "message": "🇳🇵 Nepali Legal API",
#         "docs": "/docs",
#         "health": "/health",
#         "ask_endpoint": "/ask"
#     }

# # ================= RUN SERVER =================
# if __name__ == "__main__":
#     import uvicorn
    
#     uvicorn.run(
#         app, 
#         host="0.0.0.0", 
#         port=8000,
#         log_level="info"
#     )
"""
main.py  –  Nepali Legal Assistant API
=======================================
Compatible with FastAPI 0.88+
Endpoints:
  GET  /              → API info (JSON)
  GET  /health        → server status
  GET  /domains       → available domains
  POST /ask           → main Q&A (domain in body)
  POST /ask/citizenship
  POST /ask/traffic

Run:
  uvicorn main:app --reload --port 8000

Test docs:
  http://localhost:8000/docs
"""

import time
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, validator

from step5_rag_generate import (
    generate_answer,
    get_embedder,
    get_client,
    load_dataset,
    CACHE,
    LLM_MODEL,
)

# ─────────────────────────────────────────────────────────────────────
#  LOGGING
# ─────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SUPPORTED_DOMAINS = ["citizenship", "traffic"]

# ─────────────────────────────────────────────────────────────────────
#  APP  (no lifespan — works with all FastAPI versions)
# ─────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="नेपाली कानूनी सहायक API",
    description="Nepali Legal Assistant — Citizenship & Traffic laws",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────
#  STARTUP  (works with all FastAPI versions)
# ─────────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    print("\n" + "=" * 60)
    print("🚀 Starting Nepali Legal Assistant API…")
    print(f"   LLM Model : {LLM_MODEL}")
    print("=" * 60)

    # Load embedding model
    try:
        get_embedder()
        print("✅ Embedding model loaded")
    except Exception as e:
        print(f"⚠️  Embedding model failed: {e}")

    # Connect to Ollama
    try:
        get_client()
        print("✅ Ollama connected")
    except Exception as e:
        print(f"⚠️  Ollama connection failed: {e}")
        print("   Make sure Ollama is running: ollama serve")

    # Preload BOTH domain indexes
    for domain in SUPPORTED_DOMAINS:
        try:
            load_dataset(domain, hybrid=True)
            print(f"✅ {domain} index loaded")
        except FileNotFoundError:
            print(f"⚠️  {domain} index not found — run step3_embed_store.py first")
        except Exception as e:
            print(f"⚠️  {domain} index failed: {e}")

    print("=" * 60)
    print("✅ API ready!")
    print("📖 Swagger docs : http://localhost:8000/docs")
    print("❓ Ask endpoint  : POST http://localhost:8000/ask")
    print("=" * 60 + "\n")


# ─────────────────────────────────────────────────────────────────────
#  REQUEST/RESPONSE MODELS
# ─────────────────────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str
    domain:   str = "citizenship"
    hybrid:   bool = True

    @validator("question")
    def question_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("प्रश्न खाली हुन सक्दैन")
        if len(v.strip()) < 2:
            raise ValueError("प्रश्न धेरै छोटो छ")
        return v.strip()

    @validator("domain")
    def domain_must_be_valid(cls, v):
        if v not in SUPPORTED_DOMAINS:
            raise ValueError(f"domain must be one of {SUPPORTED_DOMAINS}")
        return v


class SourceSection(BaseModel):
    section_no:    str
    subsection:    Optional[str]
    section_title: str
    relevance_pct: float


class AnswerResponse(BaseModel):
    question:    str
    domain:      str
    answer:      str
    confidence:  float
    sources:     list
    response_ms: int


# ─────────────────────────────────────────────────────────────────────
#  LOGGING MIDDLEWARE
# ─────────────────────────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    ms = int((time.time() - start) * 1000)
    log.info(f"{request.method} {request.url.path}  {response.status_code}  {ms}ms")
    return response


# ─────────────────────────────────────────────────────────────────────
#  HELPER — build response
# ─────────────────────────────────────────────────────────────────────
def _build_sources(contexts: list, scores: list) -> list:
    sources = []
    for ctx, score in zip(contexts[:5], scores[:5]):
        meta = ctx.get("metadata", {})
        sources.append({
            "section_no":    meta.get("section_no", "?"),
            "subsection":    meta.get("subsection"),
            "section_title": meta.get("section_title", ""),
            "relevance_pct": round(float(score) * 100, 1),
        })
    return sources


# ─────────────────────────────────────────────────────────────────────
#  ENDPOINTS
# ─────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
def root():
    """API information and available endpoints."""
    return {
        "name":        "नेपाली कानूनी सहायक API",
        "version":     "1.0.0",
        "status":      "running",
        "endpoints": {
            "POST /ask":             "Main Q&A endpoint",
            "POST /ask/citizenship": "Citizenship law shortcut",
            "POST /ask/traffic":     "Traffic law shortcut",
            "GET  /health":          "Server health check",
            "GET  /domains":         "List available domains",
            "GET  /docs":            "Swagger UI (interactive testing)",
        },
        "example": {
            "url":    "POST /ask",
            "body":   {
                "question": "हेल्मेट नलगाई मोटरसाइकल चलाएमा कति जरिवाना?",
                "domain":   "traffic",
            }
        }
    }


@app.get("/health", tags=["Info"])
def health():
    """Check server, model, and index status."""
    loaded = [d for d in SUPPORTED_DOMAINS if f"{d}_True" in CACHE["datasets"]]
    return {
        "status":            "ok",
        "embedder_ready":    CACHE["embedder"] is not None,
        "llm_ready":         CACHE["client"]   is not None,
        "llm_model":         LLM_MODEL,
        "loaded_domains":    loaded,
        "supported_domains": SUPPORTED_DOMAINS,
    }


@app.get("/domains", tags=["Info"])
def domains():
    """List available legal domains and their details."""
    return {
        "domains": [
            {
                "id":           "citizenship",
                "name_nepali":  "नागरिकता ऐन",
                "name_english": "Nepal Citizenship Act 2063",
                "sections":     24,
            },
            {
                "id":           "traffic",
                "name_nepali":  "यातायात व्यवस्था ऐन",
                "name_english": "Vehicle and Transport Management Act 2049",
                "sections":     180,
            },
        ]
    }


@app.post("/ask", tags=["Q&A"])
async def ask(req: QuestionRequest):
    """
    Main Q&A endpoint. Pass `domain` in the request body.

    **Example request:**
    ```json
    {
      "question": "हेल्मेट नलगाई मोटरसाइकल चलाएमा कति जरिवाना?",
      "domain": "traffic"
    }
    ```
    """
    log.info(f"❓ [{req.domain}] {req.question[:80]}")
    start = time.time()

    try:
        answer, confidence, contexts, scores = generate_answer(
            req.question, req.domain, use_hybrid=req.hybrid
        )
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Index not found. Run step3_embed_store.py first. ({e})"
        )
    except Exception as e:
        log.error(f"generate_answer error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"उत्तर उत्पन्न गर्दा त्रुटि: {str(e)}"
        )

    elapsed = int((time.time() - start) * 1000)
    log.info(f"✅ answered in {elapsed}ms  confidence={confidence:.2f}")

    return {
        "question":    req.question,
        "domain":      req.domain,
        "answer":      answer,
        "confidence":  round(float(confidence), 3),
        "sources":     _build_sources(contexts, scores),
        "response_ms": elapsed,
    }


@app.post("/ask/citizenship", tags=["Q&A"])
async def ask_citizenship(question: str, hybrid: bool = True):
    """
    Shortcut for citizenship law questions.
    Pass question as query param: `/ask/citizenship?question=...`
    """
    req = QuestionRequest(question=question, domain="citizenship", hybrid=hybrid)
    return await ask(req)


@app.post("/ask/traffic", tags=["Q&A"])
async def ask_traffic(question: str, hybrid: bool = True):
    """
    Shortcut for traffic law questions.
    Pass question as query param: `/ask/traffic?question=...`
    """
    req = QuestionRequest(question=question, domain="traffic", hybrid=hybrid)
    return await ask(req)


# ─────────────────────────────────────────────────────────────────────
#  VALIDATION ERROR HANDLER
# ─────────────────────────────────────────────────────────────────────
@app.exception_handler(422)
async def validation_error_handler(request: Request, exc):
    return JSONResponse(
        status_code=422,
        content={
            "error":   "अमान्य अनुरोध",
            "detail":  "प्रश्न र domain सही तरिकाले पठाउनुहोस्",
            "domains": SUPPORTED_DOMAINS,
            "example": {
                "question": "नागरिकता कसरी लिने?",
                "domain":   "citizenship",
            }
        },
    )


# ─────────────────────────────────────────────────────────────────────
#  RUN
# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )