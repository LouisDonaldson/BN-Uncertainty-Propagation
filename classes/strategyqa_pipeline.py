"""
StrategyQA Agentic RAG Pipeline

Adapts the AgenticRAGPipeline for the StrategyQA benchmark.
Same four nodes (Planner, Retriever, Evaluator, Generator) with:
  - Wikipedia retrieval instead of FAISS/Qdrant
  - Yes/no constrained system prompts
  - StrategyQA data loader
  - Batch evaluation loop producing results compatible with
    the BN validation notebook (bn_uprop_validation.ipynb)
"""

import json
import math
import token
import urllib.request
import requests
import numpy as np
from openai import OpenAI
from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from thefuzz import fuzz

# Import shared utilities from the refactored pipeline
from classes.agentic_rag_refactored import (
    MetricsTracker,
    extract_mean_entropy,
    extract_mean_logprob,
    extract_top_logprobs,
    semantic_divergence_from_original,
    wasserstein_divergence_from_original,
    extract_planner_intent,
    extract_evaluator_intent,
)


# ─────────────────────────────────────────────────────────────────────────────
# RAGState — same shape, yes_no answer field added
# ─────────────────────────────────────────────────────────────────────────────

class RAGState(TypedDict, total=False):
    query:              str
    plan:               Dict[str, Any]
    retrieved_docs:     List[str]
    issues:             List[str]
    done:               bool
    draft:              str
    yes_no_answer:      str            # Normalised 'yes' or 'no' extracted from draft
    p_true:             Optional[float]
    p_true_uncertainty: Optional[float]
    iterations:         int
    history:            List[object]
    entropy_metrics:    bool


# ─────────────────────────────────────────────────────────────────────────────
# Wikipedia retrieval  (replaces FAISS/Qdrant)
# ─────────────────────────────────────────────────────────────────────────────

HEADERS = {
    "User-Agent": "StrategyQA-RAG-Pipeline/1.0 (research project; louis.donaldson42@gmail.com)"
}

def search_wikipedia(entity: str, max_chars: int = 600) -> Dict[str, Any]:
    url = "https://en.wikipedia.org/w/api.php"
    try:
        r = requests.get(url, params={
            "action": "query", "list": "search",
            "srsearch": entity, "srlimit": 3, "format": "json",
        }, timeout=10, headers=HEADERS)

        if r.status_code != 200:
            raise ValueError(f"Wikipedia API error: {r.status_code} - {r.text}")

        results = r.json().get("query", {}).get("search", [])
        if not results:
            return {"text": f"No Wikipedia article found for '{entity}'.",
                    "score": 0.1, "title": ""}

        best  = max(results,
                    key=lambda x: fuzz.partial_ratio(entity.lower(), x["title"].lower()))
        title = best["title"]
        score = fuzz.partial_ratio(entity.lower(), title.lower()) / 100.0

        if score < 0.3:
            return {"text": f"No relevant article found for '{entity}'.",
                    "score": 0.1, "title": ""}

        # Fetch full intro — no exintro constraint so we get multiple paragraphs
        ext = requests.get(url, params={
            "action":      "query",
            "prop":        "extracts",
            "explaintext": True,        # plain text
            "titles":      title,
            "format":      "json",
        }, timeout=10, headers=HEADERS).json()

        for page in ext.get("query", {}).get("pages", {}).values():
            # Split into non-empty paragraphs
            paragraphs = [
                p.strip() for p in page.get("extract", "").split("\n")
                if p.strip()
            ]
            return {
                "text":       f"{title}: {paragraphs[0][:max_chars]}" if paragraphs else f"{title}: [No content]",
                "score":      score,
                "title":      title,
                "paragraphs": paragraphs,   # all paragraphs stored for section retrieval
            }

    except Exception as e:
        print(f"[WikipediaRetriever] Error retrieving '{entity}': {e}")
        return {"text": f"[Retrieval error: {e}]", "score": 0.0, "title": ""}

    return {"text": "[No result]", "score": 0.0, "title": ""}
# ─────────────────────────────────────────────────────────────────────────────
# Planner — adapted for yes/no multi-hop QA
# ─────────────────────────────────────────────────────────────────────────────

class Planner(MetricsTracker):
    SYSTEM_PROMPT = """
        You are the Planner in a yes/no question answering system backed by Wikipedia.
        Your job is to decompose the question into atomic fact-retrieval steps.

        You MUST output valid JSON:
        {
          "steps": [
            {
              "description": "What fact this step retrieves",
              "query": "Wikipedia search query"
            }
          ]
        }

        Rules:
        - Each step should retrieve ONE specific fact needed to answer the question.
        - Keep queries short and entity-focused (e.g. "Aristotle birth year").
        - Do NOT answer the question — only plan the retrieval.
        - Maximum 3 steps. If one step is enough, use one.
        """

    def __init__(self, llm, model, temperature: float = 0.2, divergence_fn=None):
        self.llm          = llm
        self.temperature  = temperature
        self.model        = model
        self.divergence_fn = divergence_fn or semantic_divergence_from_original

    def _collect_semantic_uncertainty(self, messages, original_intent, k=5):
        raw = self.llm.chat.completions.create(
            model=self.model, messages=messages, n=k,
            temperature=0.8, response_format={"type": "json_object"},
            max_tokens=256,
        )

        # Extract the full retrieval intent — all step queries concatenated
        intents = []
        for choice in raw.choices:
            try:
                plan = json.loads(choice.message.content)
                intents.append(extract_planner_intent(plan))
            except (json.JSONDecodeError, KeyError):
                intents.append("")

        # Compare every sample against the FIRST sample as reference
        # rather than clustering — more stable for short structured outputs
        intents = [s for s in intents if s]
        if not intents:
            self._semantic_entropies.append(0.0)
            return 0.0

        ref_emb = self.llm.embeddings.create(
            model="text-embedding-3-small",
            input=[extract_planner_intent(original_intent)],
        ).data[0].embedding

        sample_embs = self.llm.embeddings.create(
            model="text-embedding-3-small",
            input=intents[1:] if len(intents) > 1 else intents,
        )
        sample_embeddings = [e.embedding for e in sample_embs.data]

        divergence = self.divergence_fn(ref_emb, sample_embeddings)
        self._semantic_entropies.append(divergence)
        print(f"[Planner]  semantic_divergence={divergence:.4f}")
        return divergence

    def run(self, state: RAGState) -> Dict:
        query           = state["query"]
        entropy_metrics = state.get("entropy_metrics", False)

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user",   "content": f"Question: {query}"},
        ]

        response = self.llm.chat.completions.create(
            model=self.model, messages=messages,
            logprobs=True, top_logprobs=5,
            response_format={"type": "json_object"},
            temperature=self.temperature,
        )
        plan = json.loads(response.choices[0].message.content)

        if entropy_metrics:
            lp          = response.choices[0].logprobs.content
            mean_e      = extract_mean_entropy(lp)
            mean_lp     = extract_mean_logprob(lp)
            self._entropies.append(mean_e)
            self._mean_logprobs.append(mean_lp)
            self._top_logprobs.append(extract_top_logprobs(lp))
            print(f"[Planner]  mean_logprob={mean_lp:.4f}  mean_entropy={mean_e:.4f}")
            self._collect_semantic_uncertainty(messages, original_intent=plan)

        history = state.get("history", [])
        history.append({"planner_plan": plan})
        return {"plan": plan, "history": history}


# ─────────────────────────────────────────────────────────────────────────────
# WikipediaRetriever — replaces FAISS/Qdrant Retriever
# Same interface as original Retriever so pipeline wiring is unchanged
# ─────────────────────────────────────────────────────────────────────────────

class WikipediaRetriever(MetricsTracker):
    """
    Retrieves Wikipedia passages for each step in the planner's plan.
    Stores fuzzy relevance scores in _faiss_scores to preserve the
    get_retrieval_uncertainty() interface used by the BN validation notebook.
    """

    def __init__(self, llm):
        self.llm = llm

    def get_retrieval_uncertainty(self) -> float:
        """1 - mean relevance score. High = uncertain retrieval."""
        all_scores = [s for run in self._faiss_scores for s in run]
        return float(1.0 - np.mean(all_scores)) if all_scores else 0.5

    def get_retrieval_semantic_uncertainty(self) -> float:
        """Score variance — inconsistent relevance = uncertain retrieval."""
        all_scores = [s for run in self._faiss_scores for s in run]
        return float(np.std(all_scores)) if all_scores else 0.0

    def run(self, state: RAGState) -> Dict:
        max_char_length = 1000
        plan            = state["plan"]
        entropy_metrics = state.get("entropy_metrics", False)
        steps           = plan.get("steps", [])

        all_docs, all_scores    = [], []
        title_paragraph_idx     = {}   # tracks next paragraph index per title

        for step in steps:
            query  = step.get("query", state["query"])
            result = search_wikipedia(query, max_chars=max_char_length)
            title  = result.get("title", "")
            score  = result.get("score", 0.0)

            # Skip irrelevant results
            if score < 0.3:
                print(f"[Retriever] Skipping irrelevant result for '{query}'")
                continue

            paragraphs = result.get("paragraphs", [])
            if not paragraphs:
                continue

            # If same article retrieved again advance to next paragraph
            idx = title_paragraph_idx.get(title, 0)
            title_paragraph_idx[title] = idx + 1

            text = paragraphs[idx][:max_char_length] if idx < len(paragraphs) else paragraphs[0][:max_char_length]
            print(f"[Retriever] '{title}' paragraph {idx+1}/{len(paragraphs)}")

            all_docs.append(f"{title}: {text}")
            all_scores.append(score)

        # Fallback if all steps returned irrelevant or no results
        if not all_docs:
            fallback = search_wikipedia(state["query"])
            all_docs.append(fallback["text"])
            all_scores.append(fallback.get("score", 0.1))
            print(f"[Retriever] Using fallback query: '{state['query']}'")

        self._faiss_scores.append(all_scores)   # renamed from _faiss_scores

        if entropy_metrics:
            unc = self.get_retrieval_uncertainty()
            std = self.get_retrieval_semantic_uncertainty()
            print(f"[Retriever] scores={[f'{s:.2f}' for s in all_scores]}  "
                f"uncertainty={unc:.4f}  score_std={std:.4f}")

        history = state.get("history", [])
        history.append({"retrieved_docs": all_docs})
        return {"retrieved_docs": all_docs, "history": history}

# ─────────────────────────────────────────────────────────────────────────────
# Evaluator — adapted for yes/no sufficiency check
# ─────────────────────────────────────────────────────────────────────────────

class Evaluator(MetricsTracker):
    SYSTEM_PROMPT = """
        You are the Evaluator in a yes/no question answering system.
        Determine whether the retrieved Wikipedia passages contain enough
        facts to answer the question with yes or no.

        Output JSON only:
        {
          "missing_information": ["fact still needed", ...],
          "is_sufficient": true/false
        }

        Rules:
        - is_sufficient=true ONLY if the passages contain all facts needed
          to confidently answer yes or no.
        - If any key fact is missing, set is_sufficient=false and list
          what is missing concisely.
        - Do NOT answer the question. Only evaluate coverage.
        - Do NOT hallucinate facts not present in the passages.
        """

    def __init__(self, llm, model, max_cutoff: int = 5, temperature: float = 0.2, divergence_fn=None):
        self.llm           = llm
        self.model         = model
        self.max_cutoff    = max_cutoff
        self.temperature   = temperature
        self.divergence_fn = divergence_fn or semantic_divergence_from_original

    def _collect_semantic_uncertainty(self, messages, original_response, k=5):
        raw = self.llm.chat.completions.create(
            model=self.model, messages=messages, n=k,
            temperature=0.8, response_format={"type": "json_object"},
            max_tokens=256,
        )
        orig_emb = self.llm.embeddings.create(
            model="text-embedding-3-small", input=[original_response],
        ).data[0].embedding

        intents = []
        for choice in raw.choices:
            try:
                intents.append(extract_evaluator_intent(
                    json.loads(choice.message.content)
                ))
            except (json.JSONDecodeError, KeyError):
                intents.append("")

        intents = [s for s in intents if s]
        if not intents:
            self._semantic_entropies.append(0.0)
            return 0.0

        sample_embs = [
            e.embedding for e in self.llm.embeddings.create(
                model="text-embedding-3-small",
                input=intents,
            ).data
        ]
        div = self.divergence_fn(orig_emb, sample_embs)
        self._semantic_entropies.append(div)
        print(f"[Evaluator] semantic_divergence={div:.4f}")
        return div

    def run(self, state: RAGState) -> Dict:
        query           = state["query"]
        retrieved       = state["retrieved_docs"]
        entropy_metrics = state.get("entropy_metrics", False)

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user",   "content": f"Question: {query}"},
            {"role": "user",   "content": f"Retrieved passages:\n{retrieved}"},
        ]

        response = self.llm.chat.completions.create(
            model=self.model, messages=messages,
            response_format={"type": "json_object"},
            logprobs=True, top_logprobs=5,
            temperature=self.temperature,
        )
        evaluation_json = json.loads(response.choices[0].message.content)

        if entropy_metrics:
            lp      = response.choices[0].logprobs.content
            mean_e  = extract_mean_entropy(lp)
            mean_lp = extract_mean_logprob(lp)
            self._entropies.append(mean_e)
            self._mean_logprobs.append(mean_lp)
            self._top_logprobs.append(extract_top_logprobs(lp))
            print(f"[Evaluator] mean_logprob={mean_lp:.4f}  mean_entropy={mean_e:.4f}")
            self._collect_semantic_uncertainty(
                messages, extract_evaluator_intent(evaluation_json)
            )

        iterations = state.get("iterations", 0) + 1
        print(f"[Evaluator] iteration {iterations}  "
              f"sufficient={evaluation_json['is_sufficient']}")

        history = state.get("history", [])
        history.append({"evaluation": evaluation_json})

        if iterations >= self.max_cutoff or not state.get("retrieved_docs"):
            return {"done": True, "iterations": iterations,
                    "issues": evaluation_json["missing_information"],
                    "history": history}

        return {
            "issues":     evaluation_json["missing_information"],
            "done":       evaluation_json["is_sufficient"],
            "iterations": iterations,
            "history":    history,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Generator — constrained to yes/no output
# ─────────────────────────────────────────────────────────────────────────────

class Generator(MetricsTracker):
    SYSTEM_PROMPT = """
        You are the Generator in a yes/no question answering system. Output JSON only.
        Using ONLY the retrieved Wikipedia passages, answer the question
        with yes or no, followed by a one-sentence justification.

        Output format:
        {
          "answer": "yes" or "no",
          "justification": "one sentence grounded in the passages"
        }

        Rules:
        - Answer MUST be exactly "yes" or "no".
        - Justification MUST cite a fact from the passages.
        - Do NOT use outside knowledge.
        - If the passages are insufficient, default to "no" and state why.
        """

    def __init__(self, llm, model, temperature: float = 0.2, divergence_fn=None):
        self.llm           = llm
        self.model         = model
        self.temperature   = temperature
        self.divergence_fn = divergence_fn or semantic_divergence_from_original

    def _collect_semantic_uncertainty(self, messages, original_response, k=5):
        raw = self.llm.chat.completions.create(
            model=self.model, messages=messages, n=k,
            temperature=0.8, response_format={"type": "json_object"},
            max_tokens=256,
        )
        orig_emb = self.llm.embeddings.create(
            model="text-embedding-3-small", input=[original_response],
        ).data[0].embedding

        drafts = [c.message.content.strip() for c in raw.choices]
        sample_embs = [
            e.embedding for e in self.llm.embeddings.create(
                model="text-embedding-3-small",
                input=drafts if drafts else [""],
            ).data
        ]
        div = self.divergence_fn(orig_emb, sample_embs)
        self._semantic_entropies.append(div)
        print(f"[Generator] semantic_divergence={div:.4f}")
        return div

    def run(self, state: RAGState) -> Dict:
        query           = state["query"]
        retrieved       = state["retrieved_docs"]
        history         = state.get("history", [])
        entropy_metrics = state.get("entropy_metrics", False)

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user",   "content": f"Question: {query}"},
            {"role": "user",   "content": f"Retrieved passages:\n{retrieved}"},
        ]

        response = self.llm.chat.completions.create(
            model=self.model, messages=messages,
            response_format={"type": "json_object"},
            logprobs=True, top_logprobs=5,
            temperature=self.temperature,
        )
        draft = response.choices[0].message.content

        # Parse yes/no from structured output
        try:
            parsed     = json.loads(draft)
            yes_no     = parsed.get("answer", "").strip().lower()
            yes_no     = yes_no if yes_no in ("yes", "no") else "no"
        except (json.JSONDecodeError, KeyError):
            yes_no = "no"

        p_true = None
        p_true_uncertainty = None

        if entropy_metrics:
            lp      = response.choices[0].logprobs.content
            mean_e  = extract_mean_entropy(lp)
            mean_lp = extract_mean_logprob(lp)
            self._entropies.append(mean_e)
            self._mean_logprobs.append(mean_lp)
            self._top_logprobs.append(extract_top_logprobs(lp))
            print(f"[Generator] mean_logprob={mean_lp:.4f}  mean_entropy={mean_e:.4f}  "
                  f"answer={yes_no}")
            self._collect_semantic_uncertainty(messages, draft)

            # P(True) — self-evaluation of answer correctness
            p_true_messages = [
                {"role": "system", "content": "Does the evidence support this answer? Answer only with a single token of 'True' or 'False'."},
                {"role": "user",   "content": f"Question: {query}"},
                {"role": "user",   "content": f"Retrieved passages:\n{retrieved}"},
                {"role": "user",   "content": f"Answer: {yes_no}"},
                {"role": "user",   "content": "Is this answer correct given the passages above?"},
]

            p_true_response = self.llm.chat.completions.create(
                model=self.model,
                messages=p_true_messages,
                max_tokens=1,
                logprobs=True,
                top_logprobs=5,
                temperature=0.0,
            )
            top      = p_true_response.choices[0].logprobs.content[0].top_logprobs
            self._p_true_top_logprobs.append(
                [{"token": t.token, "logprob": t.logprob} for t in top]
            )

            true_tokens  = [t for t in top if t.token.strip().lower() in ("true",  "yes")]
            false_tokens = [t for t in top if t.token.strip().lower() in ("false", "no")]

            p_true  = math.exp(true_tokens[0].logprob)  if true_tokens  else 0.0
            p_false = math.exp(false_tokens[0].logprob) if false_tokens else 0.0

            if len(false_tokens) < 1:
                raise ValueError(f"No 'False' token found in logprobs: {top}")

            # Renormalise to binary
            total        = p_true + p_false if (p_true + p_false) > 1e-9 else 1.0
            p_true_norm  = p_true  / total
            p_false_norm = p_false / total

            p_true_uncertainty = 1.0 - p_true_norm

            self._p_true_scores.append(p_true_uncertainty)
            print(f"[Generator] p_true={p_true:.4f}  p_true_uncertainty={p_true_uncertainty:.4f}")

        history.append({
            "generator_draft": draft,
            "yes_no": yes_no,
            "p_true": p_true if entropy_metrics else None,
            "p_true_uncertainty": p_true_uncertainty if entropy_metrics else None,
        })
        return {
            "draft": draft,
            "yes_no_answer": yes_no,
            "p_true": p_true if entropy_metrics else None,
            "p_true_uncertainty": p_true_uncertainty if entropy_metrics else None,
            "history": history,
        }


# ─────────────────────────────────────────────────────────────────────────────
# StrategyQA Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class StrategyQAPipeline:
    """
    AgenticRAGPipeline adapted for StrategyQA.
    Same four nodes — Planner, WikipediaRetriever, Evaluator, Generator.
    Outputs uncertainty metrics compatible with bn_uprop_validation.ipynb.
    """

    def __init__(
        self,
        open_ai_key:     Optional[str] = None,
        llm:             Optional[OpenAI] = None,
        max_cutoff:      int  = 5,
        entropy_metrics: bool = True,
        model:           str  = "gpt-3.5-turbo",
        divergence:      str  = "cosine",
    ):
        self.entropy_metrics = entropy_metrics
        self.max_cutoff      = max_cutoff
        self.history         = []

        self.llm = llm if llm else OpenAI(api_key=open_ai_key)

        _div_fns = {
            "cosine":      semantic_divergence_from_original,
            "wasserstein": wasserstein_divergence_from_original,
        }
        if divergence not in _div_fns:
            raise ValueError(f"divergence must be 'cosine' or 'wasserstein', got '{divergence}'")
        _div_fn = _div_fns[divergence]

        self.planner_node   = Planner(self.llm,  temperature=0.8, model=model, divergence_fn=_div_fn)
        self.retriever_node = WikipediaRetriever(self.llm)
        self.evaluator_node = Evaluator(self.llm, max_cutoff=max_cutoff, model=model,
                                        temperature=0.2, divergence_fn=_div_fn)
        self.generator_node = Generator(self.llm, temperature=0.2, model=model, divergence_fn=_div_fn)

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

    def get_uncertainty_metrics(self, answer_state: Dict) -> Dict[str, Any]:
        """
        Same interface as AgenticRAGPipeline.get_uncertainty_metrics().
        Compatible with bn_uprop_validation.ipynb.
        """
        p = self.planner_node.get_entropies()
        e = self.evaluator_node.get_entropies()
        g = self.generator_node.get_entropies()

        return {
            "planner_entropy":               p["mean_entropy"],
            "evaluator_entropy":             e["mean_entropy"],
            "generator_entropy":             g["mean_entropy"],
            "planner_semantic_entropy":      p["mean_semantic_entropy"],
            "evaluator_semantic_divergence": e["mean_semantic_entropy"],
            "generator_semantic_divergence": g["mean_semantic_entropy"],
            "generator_p_true":              float(answer_state.get("p_true", 0.0)),
            "generator_p_true_uncertainty":  float(answer_state.get("p_true_uncertainty", 0.0)),
            "retrieval_uncertainty":         self.retriever_node.get_retrieval_uncertainty(),
            "retrieval_score_std":           self.retriever_node.get_retrieval_semantic_uncertainty(),
            "iterations":                    answer_state.get("iterations", 1),
            "planner_top_logprobs":          self.planner_node.get_top_logprobs(),
            "evaluator_top_logprobs":        self.evaluator_node.get_top_logprobs(),
            "generator_top_logprobs":        self.generator_node.get_top_logprobs(),
            "generator_p_true_top_logprobs": self.generator_node.get_p_true_top_logprobs(),
        }

    def run(self, query: str) -> Dict:
        """Run the pipeline on a single question."""
        self._reset_metrics()

        answer = self.app.invoke({
            "query":           query,
            "iterations":      0,
            "history":         [],          # Fresh history per question
            "entropy_metrics": self.entropy_metrics,
        })

        if self.entropy_metrics:
            answer["uncertainty_metrics"] = self.get_uncertainty_metrics(answer)

        return answer


# ─────────────────────────────────────────────────────────────────────────────
# StrategyQA Data Loader
# ─────────────────────────────────────────────────────────────────────────────

def load_strategyqa(n_examples: int = 10, seed: int = 42) -> List[Dict]:
    """
    Download StrategyQA train split from the official GitHub release
    and sample n_examples with a fixed seed for reproducibility.
    """
    url = (
        "https://raw.githubusercontent.com/eladsegal/strategyqa/"
        "main/data/strategyqa/train.json"
    )
    print("Downloading StrategyQA...")
    with urllib.request.urlopen(url) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    rng     = np.random.default_rng(seed=seed)
    indices = rng.choice(len(data), size=min(n_examples, len(data)), replace=False)
    sample  = [data[int(i)] for i in indices]

    labels = [ex["answer"] for ex in sample]
    print(f"Loaded {len(sample)} examples  "
          f"(Yes={sum(labels)}, No={sum(not l for l in labels)})")
    return sample


# ─────────────────────────────────────────────────────────────────────────────
# Answer normalisation
# ─────────────────────────────────────────────────────────────────────────────

def normalise_answer(raw: str) -> Optional[bool]:
    """Map agent string answer to boolean matching StrategyQA labels."""
    clean = raw.strip().lower()
    if clean in ("yes", "true"):  return True
    if clean in ("no",  "false"): return False
    if "yes" in clean: return True
    if "no"  in clean: return False
    return None


def is_correct(agent_answer: str, ground_truth: bool) -> bool:
    parsed = normalise_answer(agent_answer)
    return parsed == ground_truth if parsed is not None else False


# ─────────────────────────────────────────────────────────────────────────────
# Batch evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_strategyqa(
    pipeline:    StrategyQAPipeline,
    examples:    List[Dict],
    output_file: str = "strategyqa_rag_results.json",
) -> List[Dict]:
    """
    Run the pipeline on all examples, collect results and uncertainty metrics.
    Saves incrementally to output_file after each example.

    Output format matches bn_uprop_validation.ipynb's expected record schema
    so results can be dropped straight into the BN comparison notebook.
    """
    records = []

    print(f"\nEvaluating {len(examples)} examples...")
    print(f"Results → '{output_file}'")
    print("-" * 65)

    for idx, example in enumerate(examples):
        question     = example["question"]
        ground_truth = bool(example["answer"])

        print(f"\n[{idx+1}/{len(examples)}] {question[:60]}")
        print(f"  GT: {'Yes' if ground_truth else 'No'}", end="  ")

        try:
            result  = pipeline.run(question)
            yes_no  = result.get("yes_no_answer", "no")
            correct = is_correct(yes_no, ground_truth)
            metrics = result.get("uncertainty_metrics", {})

            status = "✅" if correct else "❌"
            print(f"{status}  predicted={yes_no}  "
                  f"iters={metrics.get('iterations', '?')}")

            # Print LLM responses for this question
            for entry in result.get("history", []):
                if "planner_plan" in entry:
                    print(f"  [Planner]   {json.dumps(entry['planner_plan'])}")
                if "evaluation" in entry:
                    print(f"  [Evaluator] {json.dumps(entry['evaluation'])}")
                if "generator_draft" in entry:
                    print(f"  [Generator] {entry['generator_draft']}")

            record = {
                # Core evaluation fields
                "question":     question,
                "ground_truth": ground_truth,
                "predicted":    normalise_answer(yes_no),
                "correct":      correct,

                # Uncertainty metrics — same keys as UProp results JSON
                # so bn_uprop_validation.ipynb can load either file
                "uprop_score":  metrics.get("generator_semantic_divergence", 0.0),
                "mean_iu":      metrics.get("planner_semantic_entropy",      0.0),
                "mean_eu":      metrics.get("retrieval_uncertainty",         0.0),
                "n_matching":   1,   # Placeholder — no TDP filtering here

                # Generator self-evaluation
                "p_true":                   metrics.get("generator_p_true", None),
                "p_true_uncertainty":       metrics.get("generator_p_true_uncertainty", None),

                # Full LLM response trace — one entry per agent call
                "history": result.get("history", []),

                # Full metrics for detailed analysis
                "uncertainty_metrics": metrics,
            }
            records.append(record)

        except Exception as ex:
            print(f"  ⚠️  {ex} — skipping.")
            continue

        # Save progress after each example
        with open(output_file, "w") as f:
            json.dump(records, f, indent=2)

    print(f"\n{'─'*65}")
    n_correct = sum(r["correct"] for r in records)
    print(f"Accuracy: {n_correct}/{len(records)} = {n_correct/max(len(records),1):.1%}")
    print(f"Saved to '{output_file}'")
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os

    # ── Configuration ─────────────────────────────────────────────────────────
    N_EVAL_EXAMPLES = 10        # Change to 200 for full paper comparison
    OPENAI_API_KEY  = os.environ.get("OPENAI_API_KEY", "your-api-key-here")
    OUTPUT_FILE     = "strategyqa_rag_results.json"

    # ── Build pipeline ────────────────────────────────────────────────────────
    pipeline = StrategyQAPipeline(
        open_ai_key     = OPENAI_API_KEY,
        max_cutoff      = 5,
        entropy_metrics = True,
    )

    # ── Load data ─────────────────────────────────────────────────────────────
    examples = load_strategyqa(n_examples=N_EVAL_EXAMPLES, seed=42)

    # ── Run evaluation ────────────────────────────────────────────────────────
    records = evaluate_strategyqa(pipeline, examples, output_file=OUTPUT_FILE)

    # ── Quick summary ─────────────────────────────────────────────────────────
    print("\nSample record:")
    print(json.dumps({k: v for k, v in records[0].items()
                      if k != "uncertainty_metrics"}, indent=2))
