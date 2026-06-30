import json
import math
import requests
import numpy as np
from openai import OpenAI
from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
# from classes.faiss_handler import FaissStore


# ─────────────────────────────────────────────────────────────────────────────
# Shared utilities
# ─────────────────────────────────────────────────────────────────────────────

def logprob_entropy(top_logprobs: list) -> float:
    """
    Entropy over the top-k token distribution at one position.
    Normalises the truncated top-k probabilities before computing.
    """
    probs = [math.exp(lp) for lp in top_logprobs]
    Z     = sum(probs)
    probs = [p / Z for p in probs]
    return -sum(p * math.log(p) for p in probs if p > 0)


def extract_mean_entropy(logprobs_content) -> float:
    """Mean per-token entropy across a full generation."""
    if not logprobs_content:
        return 0.0
    entropies = [
        logprob_entropy([alt.logprob for alt in t.top_logprobs])
        for t in logprobs_content if t.top_logprobs
    ]
    return float(np.mean(entropies)) if entropies else 0.0


def extract_mean_logprob(logprobs_content) -> float:
    """Length-normalised mean log p(token) across a generation."""
    if not logprobs_content:
        return -1.0
    return sum(t.logprob for t in logprobs_content) / len(logprobs_content)


def extract_top_logprobs(logprobs_content) -> List[Dict]:
    """
    Serialise the top-k logprobs for every token position into a plain list.
    Each element: {token, logprob, top_logprobs: [{token, logprob}, ...]}
    """
    if not logprobs_content:
        return []
    return [
        {
            "token":       t.token,
            "logprob":     t.logprob,
            "top_logprobs": [
                {"token": alt.token, "logprob": alt.logprob}
                for alt in (t.top_logprobs or [])
            ],
        }
        for t in logprobs_content
    ]


# ── Semantic uncertainty utilities ────────────────────────────────────────────

def cosine_similarity(a: list, b: list) -> float:
    a, b  = np.array(a), np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0


def cluster_by_similarity(embeddings: List[list], threshold: float = 0.85) -> List[int]:
    """
    Greedy single-linkage clustering by cosine similarity.
    Returns one cluster index per sample.
    threshold=0.85 suits short structured outputs (planner, evaluator).
    Use 0.75 for longer generator outputs.
    """
    cluster_ids   = [-1] * len(embeddings)
    cluster_reprs = []
    for i, emb in enumerate(embeddings):
        assigned = False
        for c_id, repr_emb in enumerate(cluster_reprs):
            if cosine_similarity(emb, repr_emb) >= threshold:
                cluster_ids[i] = c_id
                assigned = True
                break
        if not assigned:
            cluster_ids[i] = len(cluster_reprs)
            cluster_reprs.append(emb)
    return cluster_ids


def semantic_entropy(cluster_ids: List[int]) -> float:
    """
    SE = -Σ_c p(c) log p(c) over semantic clusters.
    0.0 = all samples identical semantically.
    log(k) = maximally diverse (each sample its own cluster).
    """
    n = len(cluster_ids)
    if n == 0:
        return 0.0
    counts = {}
    for c in cluster_ids:
        counts[c] = counts.get(c, 0) + 1
    return -sum((cnt / n) * math.log(cnt / n) for cnt in counts.values())


def extract_planner_intent(plan_json: dict) -> str:
    """Concatenate step queries — the semantic retrieval intent of a plan."""
    return " | ".join(s.get("query", "") for s in plan_json.get("steps", []))


def extract_evaluator_intent(eval_json: dict) -> str:
    sufficient = "sufficient" if eval_json.get("is_sufficient") else "not sufficient"
    missing    = " ".join(eval_json.get("missing_information", []))
    # Repeat the verdict to give it more weight in the embedding
    return f"{sufficient}. {sufficient}. Missing: {missing}".strip()


def semantic_divergence_from_original(
    original_embedding: list,
    sample_embeddings:  List[list],
) -> float:
    """
    Mean cosine distance between re-sampled outputs and the committed output.
    Returns a value in [0, 1]: 0 = all samples identical, 1 = maximally different.
    """
    similarities = [
        cosine_similarity(original_embedding, s_emb)
        for s_emb in sample_embeddings
    ]
    mean_similarity = float(np.mean(similarities)) if similarities else 1.0
    return 1.0 - mean_similarity


def wasserstein_divergence_from_original(
    original_embedding: list,
    sample_embeddings:  List[list],
) -> float:
    """
    Wasserstein-1 distance between the committed output (point mass at
    original_embedding) and the empirical distribution of re-sampled outputs.

    W1(δ_orig, (1/n)Σδ_{s_i}) = (1/n) Σ ||orig - s_i||_2

    Returns 0.0 when all re-samples are identical to original (certain).
    Range is [0, 2] for unit-norm embeddings (OpenAI text-embedding-3-small).
    """
    orig = np.array(original_embedding)
    distances = [np.linalg.norm(orig - np.array(s)) for s in sample_embeddings]
    return float(np.mean(distances)) if distances else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# MetricsTracker
# ─────────────────────────────────────────────────────────────────────────────

class MetricsTracker:
    def __init__(self):
        self._entropies:           List[float]       = []
        self._mean_logprobs:       List[float]       = []
        self._faiss_scores:        List[List[float]] = []
        self._qdrant_scores:       List[List[float]] = []
        self._semantic_entropies:  List[float]       = []
        self._p_true_scores:       List[float]       = []
        self._top_logprobs:        List[List[Dict]]  = []
        self._p_true_top_logprobs: List[List[Dict]]  = []


    def reset_metrics(self):
        """Call before each pipeline run to prevent cross-run accumulation."""
        self._entropies           = []
        self._mean_logprobs       = []
        self._faiss_scores        = []
        self._qdrant_scores       = []
        self._semantic_entropies  = []
        self._p_true_scores       = []
        self._top_logprobs        = []
        self._p_true_top_logprobs = []

    def get_entropies(self) -> Dict[str, Any]:
        """
        Structured uncertainty summary for this node.
        Both token-level (logprob) and semantic entropy included.
        """
        return {
            "entropies":             self._entropies,
            "mean_entropy":          float(np.mean(self._entropies))          if self._entropies          else 0.0,
            "semantic_entropies":    self._semantic_entropies,
            "mean_semantic_entropy": float(np.mean(self._semantic_entropies)) if self._semantic_entropies else 0.0,
        }

    def get_top_logprobs(self) -> List[List[Dict]]:
        """
        Top-k logprobs for every token in each main LLM call made by this node.
        Returns a list of calls; each call is a list of per-token dicts:
          [{token, logprob, top_logprobs: [{token, logprob}, ...]}, ...]
        """
        return list(self._top_logprobs)

    def get_p_true_top_logprobs(self) -> List[List[Dict]]:
        """Top-k logprobs from each p_true self-evaluation call (Generator only)."""
        return list(self._p_true_top_logprobs)


# # ─────────────────────────────────────────────────────────────────────────────
# # RAGState
# # ─────────────────────────────────────────────────────────────────────────────

# class RAGState(TypedDict, total=False):
#     query:           str
#     plan:            Dict[str, Any]
#     retrieved_docs:  List[str]
#     issues:          List[str]
#     done:            bool
#     draft:           str
#     iterations:      int
#     history:         List[object]
#     entropy_metrics: bool


# # ─────────────────────────────────────────────────────────────────────────────
# # Planner
# # ─────────────────────────────────────────────────────────────────────────────

# class Planner(MetricsTracker):
#     SYSTEM_PROMPT = """
#         You are the Planner in a retrieval-augmented agentic system.
#         Your job is to break the user query into a structured retrieval plan.

#         You MUST output valid JSON with the following fields:
#         {
#           "steps": [
#             {
#               "description": "What this step retrieves",
#               "query": "semantic search query",
#               "filters": { "type": "...", ... }
#             }
#           ]
#         }

#         Available metadata types: document_chunk, turbine_distance,
#         distance_from_port, power_curve.

#         Rules: Use semantic queries for meaning. Use metadata filters when
#         possible. Keep steps minimal and targeted. Do NOT answer the user.
#         Only produce the plan.
#         """

#     def __init__(self, llm, temperature: float = 0.2):
#         super().__init__()
#         self.llm         = llm
#         self.temperature = temperature

#     def _collect_semantic_uncertainty(
#         self,
#         messages: List[Dict],
#         k: int = 5,
#         threshold: float = 0.85,
#     ) -> float:
#         """
#         Draw K independent plan samples at high temperature, embed the
#         retrieval intent of each, cluster by cosine similarity, and return SE.

#         What we are measuring:
#           Does the planner consistently target the same information, or
#           does it generate semantically different retrieval strategies
#           across samples? High SE = planner is uncertain about what to retrieve.

#         k=5 balances diversity signal vs. API cost.
#         threshold=0.85 treats near-identical queries as the same cluster.
#         """
#         raw = self.llm.chat.completions.create(
#             model="gpt-4.1",
#             messages=messages,
#             n=k,
#             temperature=0.8,
#             response_format={"type": "json_object"},
#             max_tokens=512,
#         )

#         intents = []
#         for choice in raw.choices:
#             try:
#                 plan = json.loads(choice.message.content)
#                 intents.append(extract_planner_intent(plan))
#             except (json.JSONDecodeError, KeyError):
#                 intents.append("")   # malformed → own cluster

#         embed_resp = self.llm.embeddings.create(
#             model="text-embedding-3-small",
#             input=intents if intents else [""],
#         )
#         embeddings  = [e.embedding for e in embed_resp.data]
#         cluster_ids = cluster_by_similarity(embeddings, threshold=threshold)
#         se          = semantic_entropy(cluster_ids)

#         self._semantic_entropies.append(se)
#         print(f"[Planner]  semantic_entropy={se:.4f}  "
#               f"n_clusters={max(cluster_ids)+1}/{k}")
#         return se

#     def run(self, state: RAGState) -> Dict:
#         query           = state["query"]
#         entropy_metrics = state.get("entropy_metrics", False)

#         messages = [
#             {"role": "system", "content": self.SYSTEM_PROMPT},
#             {"role": "user",   "content": f"User query: {query}"},
#         ]

#         # Committed generation (greedy-ish at low temperature)
#         response = self.llm.chat.completions.create(
#             model="gpt-4.1",
#             messages=messages,
#             logprobs=True,
#             top_logprobs=5,
#             response_format={"type": "json_object"},
#             temperature=self.temperature,
#         )
#         plan = json.loads(response.choices[0].message.content)

#         if entropy_metrics:
#             lp_content   = response.choices[0].logprobs.content
#             mean_entropy = extract_mean_entropy(lp_content)
#             mean_lp      = extract_mean_logprob(lp_content)
#             self._entropies.append(mean_entropy)
#             self._mean_logprobs.append(mean_lp)
#             print(f"[Planner]  mean_logprob={mean_lp:.4f}  "
#                   f"mean_entropy={mean_entropy:.4f}")

#             # Semantic uncertainty: draw K diverse samples and cluster
#             self._collect_semantic_uncertainty(messages)

#         history = state.get("history", [])
#         history.append({"planner_plan": plan})
#         return {"plan": plan, "history": history}


# # ─────────────────────────────────────────────────────────────────────────────
# # Retriever
# # ─────────────────────────────────────────────────────────────────────────────

# class Retriever(MetricsTracker):
#     """
#     No LLM calls here so no token-level entropy.
#     Semantic uncertainty is captured via FAISS score variance instead:
#     low / variable scores = uncertain retrieval.
#     """

#     def __init__(self, qdrant_url, qdrant_api_key, faiss_store, llm):
#         super().__init__()
#         self.qdrant_url     = qdrant_url
#         self.qdrant_api_key = qdrant_api_key
#         self.faiss_store    = faiss_store
#         self.llm            = llm

#     def embed_text(self, text: str) -> list:
#         return self.llm.embeddings.create(
#             model="text-embedding-3-small", input=text
#         ).data[0].embedding

#     def normalize_filter(self, f):
#         if not f:
#             return None
#         if "type" in f and "must" not in f:
#             return {"must": [{"key": "type", "match": {"value": f["type"]}}]}
#         return f

#     def vector_search(self, query_vector, query_filter=None, limit=5) -> Dict:
#         payload = {
#             "vector": {"name": "text_vector",
#                        "vector": [float(x) for x in query_vector]},
#             "limit":  limit,
#             "with_payload": True,
#         }
#         qf = self.normalize_filter(query_filter)
#         if qf:
#             payload["filter"] = qf
#         out    = requests.post(
#             f"{self.qdrant_url}/collections/oswop_metadata/points/search",
#             headers={"api-key": self.qdrant_api_key,
#                      "Content-Type": "application/json"},
#             data=json.dumps(payload),
#         ).json()
#         docs, scores = [], []
#         for p in out.get("result", []):
#             pl = p.get("payload", {})
#             if pl:
#                 docs.append(pl.get("text", ""))
#                 scores.append(p["score"])
#         return {"docs": docs, "score": scores}

#     def faiss_search(self, query_text: str, k: int = 5) -> Dict:
#         results = self.faiss_store.search(query_text, k=k)
#         docs, scores = [], []
#         for r in results:
#             docs.append(r["text"])
#             scores.append(1 / (1 + r["distance"]))
#         return {"docs": docs, "score": scores}

#     def get_retrieval_uncertainty(self) -> float:
#         """
#         Retrieval uncertainty = 1 - mean(FAISS scores).
#         High mean score = documents closely match query = certain retrieval.
#         """
#         all_scores = [s for run in self._faiss_scores for s in run]
#         return float(1.0 - np.mean(all_scores)) if all_scores else 0.5

#     def get_retrieval_semantic_uncertainty(self) -> float:
#         """
#         Score variance across retrieved documents as a semantic uncertainty proxy.
#         High variance = retrieved docs are inconsistently relevant = uncertain.
#         """
#         all_scores = [s for run in self._faiss_scores for s in run]
#         return float(np.std(all_scores)) if all_scores else 0.0

#     def run(self, state: RAGState) -> Dict:
#         query_text      = state["query"]
#         entropy_metrics = state.get("entropy_metrics", False)

#         faiss_docs = self.faiss_search(query_text, k=5)
#         self._faiss_scores.append(faiss_docs["score"])

#         if entropy_metrics:
#             unc = self.get_retrieval_uncertainty()
#             var = self.get_retrieval_semantic_uncertainty()
#             print(f"[Retriever] FAISS scores: "
#                   f"{[f'{s:.3f}' for s in faiss_docs['score']]}  "
#                   f"uncertainty={unc:.4f}  score_std={var:.4f}")

#         all_docs = faiss_docs["docs"]
#         history  = state.get("history", [])
#         history.append({"retrieved_docs": all_docs})
#         return {"retrieved_docs": all_docs, "history": history}


# # ─────────────────────────────────────────────────────────────────────────────
# # Evaluator
# # ─────────────────────────────────────────────────────────────────────────────

# class Evaluator(MetricsTracker):
#     SYSTEM_PROMPT = """
#         You are the Evaluator in a retrieval-augmented system.
#         Determine whether the retrieved documents contain enough information
#         to answer the user's query.

#         Output JSON only:
#         {
#           "missing_information": ["description", ...],
#           "is_sufficient": true/false
#         }

#         Rules: is_sufficient=true only if documents fully answer the query.
#         Do NOT answer the question. Do NOT hallucinate. Only evaluate coverage.
#         """

#     def __init__(self, llm, max_cutoff: int = 15, temperature: float = 0.2):
#         super().__init__()
#         self.llm         = llm
#         self.max_cutoff  = max_cutoff
#         self.temperature = temperature

#     def _collect_semantic_uncertainty(
#         self,
#         messages:            List[Dict],
#         original_response:   str,
#         k:                   int = 5,
#     ) -> float:
#         """
#         Draw K re-samples of the evaluator response and measure mean
#         cosine distance from the committed (original) output.

#         We use divergence-from-original rather than within-sample clustering
#         because JSON-constrained outputs collapse into one cluster even at
#         temperature=0.8, giving SE=0 regardless of actual uncertainty.

#         What we are measuring:
#           If we had rolled differently at this evaluation step, how different
#           would the sufficiency verdict and missing-info list have been?
#           High divergence = evaluator is uncertain about document coverage.
#         """
#         # Embed the original committed response
#         orig_embed_resp = self.llm.embeddings.create(
#             model="text-embedding-3-small",
#             input=[original_response],
#         )
#         original_embedding = orig_embed_resp.data[0].embedding

#         # Draw K re-samples at higher temperature
#         raw = self.llm.chat.completions.create(
#             model="gpt-4.1",
#             messages=messages,
#             n=k,
#             temperature=0.8,
#             response_format={"type": "json_object"},
#             max_tokens=512,
#         )

#         # Extract intent strings and embed in one batch call
#         intents = []
#         for choice in raw.choices:
#             try:
#                 ev = json.loads(choice.message.content)
#                 intents.append(extract_evaluator_intent(ev))
#             except (json.JSONDecodeError, KeyError):
#                 intents.append("")

#         sample_embed_resp = self.llm.embeddings.create(
#             model="text-embedding-3-small",
#             input=intents if intents else [""],
#         )
#         sample_embeddings = [e.embedding for e in sample_embed_resp.data]

#         divergence = semantic_divergence_from_original(
#             original_embedding, sample_embeddings
#         )
#         self._semantic_entropies.append(divergence)
#         print(f"[Evaluator] semantic_divergence_from_original={divergence:.4f}")
#         return divergence

#     def run(self, state: RAGState) -> Dict:
#         query           = state["query"]
#         retrieved       = state["retrieved_docs"]
#         entropy_metrics = state.get("entropy_metrics", False)

#         messages = [
#             {"role": "system", "content": self.SYSTEM_PROMPT},
#             {"role": "user",   "content": f"User query: {query}"},
#             {"role": "user",   "content": f"Retrieved documents:\n{retrieved}"},
#         ]

#         response = self.llm.chat.completions.create(
#             model="gpt-4.1",
#             messages=messages,
#             response_format={"type": "json_object"},
#             logprobs=True,
#             top_logprobs=5,
#             temperature=self.temperature,
#         )
#         evaluation_json = json.loads(response.choices[0].message.content)

#         if entropy_metrics:
#             lp_content   = response.choices[0].logprobs.content
#             mean_entropy = extract_mean_entropy(lp_content)
#             mean_lp      = extract_mean_logprob(lp_content)
#             self._entropies.append(mean_entropy)
#             self._mean_logprobs.append(mean_lp)
#             print(f"[Evaluator] mean_logprob={mean_lp:.4f}  "
#                   f"mean_entropy={mean_entropy:.4f}")
#             # Pass original committed response so re-samples are compared to it
#             original_response = extract_evaluator_intent(evaluation_json)
#             self._collect_semantic_uncertainty(messages, original_response)

#         iterations = state.get("iterations", 0) + 1
#         print(f"[Evaluator] iteration {iterations}")

#         history = state.get("history", [])
#         history.append({"evaluation": evaluation_json})

#         if iterations >= self.max_cutoff or not state.get("retrieved_docs"):
#             return {"done": True, "iterations": iterations,
#                     "issues": evaluation_json["missing_information"],
#                     "history": history}

#         return {
#             "issues":     evaluation_json["missing_information"],
#             "done":       evaluation_json["is_sufficient"],
#             "iterations": iterations,
#             "history":    history,
#         }


# # ─────────────────────────────────────────────────────────────────────────────
# # Generator
# # ─────────────────────────────────────────────────────────────────────────────

# class Generator(MetricsTracker):
#     SYSTEM_PROMPT = """
#         You are the Generator in a retrieval-augmented system.
#         Write a final answer using ONLY the retrieved documents.

#         Rules: Ground every statement in the retrieved documents.
#         If the documents do not contain the answer, say so explicitly.
#         Do NOT use outside knowledge. Do NOT hallucinate.
#         Be concise, factual, and clear.
#         Do NOT mention the retrieval process.
#         """

#     def __init__(self, llm, temperature: float = 0.2):
#         super().__init__()
#         self.llm         = llm
#         self.temperature = temperature

#     def _collect_semantic_uncertainty(
#         self,
#         messages:          List[Dict],
#         original_response: str,
#         k:                 int = 5,
#     ) -> float:
#         """
#         Draw K re-samples of the generator response and measure mean
#         cosine distance from the committed (original) draft.

#         We use divergence-from-original rather than within-sample clustering
#         because even at temperature=0.8, generator outputs on the same
#         retrieved context tend to be similar enough to cluster into one group.

#         What we are measuring:
#           If the generator had sampled differently given the same retrieved
#           docs, how different would the answer have been? High divergence =
#           the generator is genuinely uncertain about the correct answer.
#           This is the closest analogue to UProp's IU at the final step.
#         """
#         # Embed the original committed draft
#         orig_embed_resp = self.llm.embeddings.create(
#             model="text-embedding-3-small",
#             input=[original_response],
#         )
#         original_embedding = orig_embed_resp.data[0].embedding

#         # Draw K re-samples at higher temperature for diversity
#         raw = self.llm.chat.completions.create(
#             model="gpt-4.1",
#             messages=messages,
#             n=k,
#             temperature=0.8,
#             max_tokens=512,
#         )
#         drafts = [choice.message.content.strip() for choice in raw.choices]

#         sample_embed_resp = self.llm.embeddings.create(
#             model="text-embedding-3-small",
#             input=drafts if drafts else [""],
#         )
#         sample_embeddings = [e.embedding for e in sample_embed_resp.data]

#         divergence = semantic_divergence_from_original(
#             original_embedding, sample_embeddings
#         )
#         self._semantic_entropies.append(divergence)
#         print(f"[Generator] semantic_divergence_from_original={divergence:.4f}")
#         return divergence

#     def run(self, state: RAGState) -> Dict:
#         query           = state["query"]
#         retrieved       = state["retrieved_docs"]
#         history         = state.get("history", [])
#         entropy_metrics = state.get("entropy_metrics", False)

#         messages = [
#             {"role": "system", "content": self.SYSTEM_PROMPT},
#             {"role": "user",   "content": f"User query: {query}"},
#             {"role": "user",   "content": f"Retrieved documents:\n{retrieved}"},
#             {"role": "user",   "content": f"History:\n{history}"},
#         ]

#         response = self.llm.chat.completions.create(
#             model="gpt-4.1",
#             messages=messages,
#             logprobs=True,
#             top_logprobs=5,
#             temperature=self.temperature,
#         )
#         draft = response.choices[0].message.content

#         if entropy_metrics:
#             lp_content   = response.choices[0].logprobs.content
#             mean_entropy = extract_mean_entropy(lp_content)
#             mean_lp      = extract_mean_logprob(lp_content)
#             self._entropies.append(mean_entropy)
#             self._mean_logprobs.append(mean_lp)
#             print(f"[Generator] mean_logprob={mean_lp:.4f}  "
#                   f"mean_entropy={mean_entropy:.4f}")
#             # Compare re-samples against the committed draft
#             self._collect_semantic_uncertainty(messages, draft)

#         history.append({"generator_draft": draft})
#         return {"draft": draft, "history": history}


# ─────────────────────────────────────────────────────────────────────────────
# AgenticRAGPipeline
# ─────────────────────────────────────────────────────────────────────────────

# class AgenticRAGPipeline:
    def __init__(
        self,
        qdrant_url:           str,
        qdrant_api_key:       str,
        faiss_ingestion_file: str,
        open_ai_key:          Optional[str] = None,
        llm:                  Optional[OpenAI] = None,
        max_cutoff:           int  = 5,
        entropy_metrics:      bool = False,
    ):
        self.history         = []
        self.entropy_metrics = entropy_metrics
        self.qdrant_url      = qdrant_url
        self.qdrant_api_key  = qdrant_api_key
        self.max_cutoff      = max_cutoff

        self.llm = llm if llm else OpenAI(api_key=open_ai_key)

        self.faiss_store = FaissStore(faiss_ingestion_file)
        self.faiss_store.build()

        self.planner_node   = Planner(self.llm,   temperature=0.2)
        self.retriever_node = Retriever(qdrant_url, qdrant_api_key,
                                        self.faiss_store, self.llm)
        self.evaluator_node = Evaluator(self.llm, max_cutoff=max_cutoff,
                                        temperature=0.2)
        self.generator_node = Generator(self.llm, temperature=0.2)

        self.app = self._build()

    def _build(self):
        workflow = StateGraph(RAGState)
        workflow.add_node("planner",   self.planner_node.run)
        workflow.add_node("retriever", self.retriever_node.run)
        workflow.add_node("evaluator", self.evaluator_node.run)
        workflow.add_node("generator", self.generator_node.run)

        workflow.add_edge("planner",   "retriever")
        workflow.add_edge("retriever", "evaluator")
        workflow.add_conditional_edges(
            "evaluator",
            lambda state: "done" if state["done"] else "not_done",
            {"done": "generator", "not_done": "planner"},
        )
        workflow.add_edge("generator", END)
        workflow.set_entry_point("planner")
        return workflow.compile()

    def _reset_metrics(self):
        for node in (self.planner_node, self.retriever_node,
                     self.evaluator_node, self.generator_node):
            node.reset_metrics()

    def get_uncertainty_metrics(self, answer_state: Dict) -> Dict[str, float]:
        """
        Extract all uncertainty signals after a run.
        Both token-level and semantic entropy included per node.
        Feeds directly into BN evidence on PlannerUnc and RetrievalUnc.
        """
        p  = self.planner_node.get_entropies()
        e  = self.evaluator_node.get_entropies()
        g  = self.generator_node.get_entropies()

        return {
            # Token-level (logprob) entropy — IU proxy
            "planner_entropy":            p["mean_entropy"],
            "evaluator_entropy":          e["mean_entropy"],
            "generator_entropy":          g["mean_entropy"],

            # Semantic uncertainty per node
            # Planner: SE over clustered re-samples (how diverse are retrieval strategies?)
            # Evaluator/Generator: divergence from committed output (how much could it have varied?)
            "planner_semantic_entropy":          p["mean_semantic_entropy"],
            "evaluator_semantic_divergence":     e["mean_semantic_entropy"],
            "generator_semantic_divergence":     g["mean_semantic_entropy"],

            # Retrieval uncertainty — EU proxy from FAISS scores
            "retrieval_uncertainty":      self.retriever_node.get_retrieval_uncertainty(),
            "retrieval_score_std":        self.retriever_node.get_retrieval_semantic_uncertainty(),

            # Loop count — EU proxy (each extra loop = propagated uncertainty)
            "iterations":                 answer_state.get("iterations", 1),
        }

    def run(self, query: str) -> Dict:
        self._reset_metrics()

        answer = self.app.invoke({
            "query":           query,
            "iterations":      0,
            "history":         self.history,
            "entropy_metrics": self.entropy_metrics,
        })

        self.history = answer["history"]
        print("\nFinal answer:", answer["draft"])

        if self.entropy_metrics:
            metrics = self.get_uncertainty_metrics(answer)
            print("\n── Uncertainty metrics ──────────────────────────────────")
            for k, v in metrics.items():
                print(f"  {k:<36} {v:.4f}")
            answer["uncertainty_metrics"] = metrics

        return answer