import logging
from pathlib import Path
import re
from typing import Literal
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, END
from backend.app.core.config import get_settings
from backend.app.rag.state import AgentState, RouteDecision, EvidenceGrade
from backend.app.rag.vectorstore import get_retriever
from backend.app.services.ingestion_registry import get_file_record

logger = logging.getLogger(__name__)
settings = get_settings()

_llm = None
_web_search = None
_FALLBACK_CHUNK_REFERENCE = re.compile(r"\bFallback\s+Chunk\s+(\d+)\b", re.IGNORECASE)

def _jurisdiction_for(question: str) -> str:
    lowered = question.lower()
    for jurisdiction, terms in {
        "India": ("india", "indian", "ip india"),
        "United States": ("united states", "u.s.", "uspto", "american"),
        "United Kingdom": ("united kingdom", "british"),
        "European Union": ("european union", "epo"),
    }.items():
        if any(term in lowered for term in terms):
            return jurisdiction
    return "India"

def llm():
    global _llm
    if _llm is None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is missing")
        kwargs = {
            "model": settings.openai_model,
            "temperature": 0,
            "api_key": settings.openai_api_key,
        }
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        _llm = ChatOpenAI(**kwargs)
    return _llm

def web_search_tool():
    global _web_search
    if _web_search is None:
        if not settings.tavily_api_key:
            raise RuntimeError("TAVILY_API_KEY is missing")
        _web_search = TavilySearch(
            tavily_api_key=settings.tavily_api_key,
            max_results=5,
            topic="general",
            include_answer=True,
            include_raw_content=False,
        )
    return _web_search

def add_trace(state: AgentState, message: str):
    return [*state.get("trace", []), message]

def route_question(state: AgentState):
    if state.get("attached_docs"):
        return {
            "source_used": "kb",
            "trace": add_trace(state, "Attached file → answer from uploaded content"),
        }
    router = llm().with_structured_output(RouteDecision, method="json_mode")
    decision = router.invoke(f"""
You route messages for an Ayusaarthi knowledge-base assistant.
Use kb only for questions related to intellectual property rights or AYUSH legal and
regulatory matters, including patents, trademarks, geographical indications, trade
secrets, copyright when relevant to IPR, TKDL/traditional knowledge, patent filing,
IPR disputes, licensing, infringement, and AYUSH compliance or advertising rules.
Use web for IPR/AYUSH questions asking for current, latest, today, 2026, recent,
in-force, amended, or updated rules, fees, deadlines, forms, or procedures. Current
questions must not rely only on possibly stale private documents.
Use direct only for greetings, thanks, or simple conversation.
Use out_of_scope for general AI, software, programming, mathematics, finance,
medicine, education, politics, or any topic unrelated to IPR or AYUSH law/regulation.
Do not answer out-of-scope questions and never route them through the knowledge base.
Question: {state['question']}
Return valid JSON like {{"route":"kb"}}, {{"route":"web"}}, {{"route":"direct"}}, or {{"route":"out_of_scope"}}.
""")
    return {
        "source_used": decision.route,
        "web_only": decision.route == "web",
        "llm_calls": state.get("llm_calls", 0) + 1,
        "trace": add_trace(state, f"Router → {decision.route.upper()}"),
    }

def route_after_router(state: AgentState) -> Literal["retrieve_kb", "search_web", "direct_answer", "out_of_scope"]:
    if state["source_used"] == "kb":
        return "retrieve_kb"
    if state["source_used"] == "web":
        return "search_web"
    if state["source_used"] == "out_of_scope":
        return "out_of_scope"
    return "direct_answer"

def retrieve_kb(state: AgentState):
    docs = state.get("attached_docs") or get_retriever().invoke(state["current_query"])
    if settings.rag_retrieval_debug:
        excerpt_limit = max(80, min(int(settings.rag_retrieval_excerpt_chars), 1000))
        logger.info(
            "RAG_RETRIEVED_CHUNKS question=%r count=%d",
            state.get("question", "")[:500],
            len(docs),
        )
        for rank, document in enumerate(docs, start=1):
            metadata = document.metadata or {}
            source = (
                metadata.get("filename")
                or metadata.get("file_name")
                or metadata.get("document_name")
                or metadata.get("source")
                or metadata.get("title")
            )
            if not source:
                # Resolve the Drive file name through the existing registry only for diagnostics.
                source = _readable_source_name(document)
            excerpt = " ".join(document.page_content.split())[:excerpt_limit]
            logger.info(
                "RAG_RETRIEVED_CHUNK rank=%d score=%s source=%r document_id=%r "
                "domain=%r sub_domain=%r section=%r chunk_type=%r chunk_order=%r excerpt=%r",
                rank,
                metadata.get("_score", metadata.get("score", "not provided")),
                source,
                metadata.get("document_id", ""),
                metadata.get("domain", ""),
                metadata.get("sub_domain", ""),
                metadata.get("section_label", metadata.get("section", "")),
                metadata.get("chunk_type", ""),
                metadata.get("chunk_order", metadata.get("chunk_index", "")),
                excerpt,
            )
    return {"kb_docs": docs, "trace": add_trace(state, f"Private KB retrieval → {len(docs)} chunks")}


_STOP_WORDS = {
    "about", "after", "also", "and", "are", "can", "does", "for", "from",
    "how", "into", "that", "the", "their", "this", "what", "when", "which",
    "with", "you",
}
_TOPIC_ALIASES = {
    "advertis": {"advertis", "claim", "endorse", "promotion", "promot"},
    "gi": {"geograph", "indication", "regional"},
    "patent": {"patent", "invention", "prior", "novelty", "invent"},
    "trademark": {"trademark", "brand", "logo"},
    "copyright": {"copyright", "author", "creative"},
    "ayush": {"ayush", "ayur", "siddha", "unani", "homoeopath"},
    "drug": {"drug", "medicine", "formulat", "remed", "therapeut"},
}


def _deterministic_kb_grade(question: str, docs) -> str:
    """Require evidence for the question's specific topic, not generic keyword overlap."""
    if not docs:
        return "weak"

    question_terms = {
        term for term in re.findall(r"[a-z0-9]+", question.lower())
        if len(term) >= 4 and term not in _STOP_WORDS
    }
    if not question_terms:
        return "weak"

    question_topics = {
        topic for topic, aliases in _TOPIC_ALIASES.items()
        if any(term.startswith(alias) for term in question_terms for alias in aliases)
    }
    specific_topics = question_topics & {"advertis", "gi", "patent", "trademark", "copyright"}

    # These concepts must appear in the evidence text itself. A broad domain name
    # such as 02_AYUSH_DRUG_REGULATION is not enough to prove advertising relevance.
    topic_evidence_terms = {
        "advertis": ("advertis", "misleading", "objectionable", "publicity", "promotional", "endorsement", "claim"),
        "gi": ("geographical indication", "geographic indication", "indication of source"),
        "patent": ("patent", "patentability", "invention", "inventive step", "prior art"),
        "trademark": ("trademark", "trade mark", "brand mark"),
        "copyright": ("copyright", "authorship", "literary work", "artistic work"),
    }
    legal_signals = (
        "act", "rule", "regulation", "section", "shall", "must", "prohibit",
        "restriction", "restricted", "permission", "permitted", "offence",
        "penalty", "application", "applicant", "filing", "authority",
    )

    best_direct_overlap = 0
    best_topic_signal = False
    best_legal_signal = False
    for document in docs:
        evidence = (document.page_content or "").lower()
        document_domain = str(document.metadata.get("domain") or "").lower()
        evidence_terms = set(re.findall(r"[a-z0-9]+", evidence))
        direct_overlap = sum(
            1 for term in question_terms
            if any(word == term or (len(term) >= 5 and word.startswith(term[:5])) for word in evidence_terms)
        )
        best_direct_overlap = max(best_direct_overlap, direct_overlap)
        topic_signal = False
        for topic in specific_topics:
            aliases = topic_evidence_terms.get(topic, ())
            if any(alias in evidence for alias in aliases):
                topic_signal = True
                break
        domain_signal = any(
            topic == "advertis" and ("advertis" in document_domain or "06_advertising" in document_domain)
            for topic in specific_topics
        )
        legal_signal = any(
            re.search(r"\b" + re.escape(signal) + r"[a-z]*\b", evidence)
            for signal in legal_signals
        )
        best_topic_signal = best_topic_signal or topic_signal
        best_legal_signal = best_legal_signal or legal_signal

        if specific_topics:
            # Specific IPR intent (e.g. advertising rules) requires an explicit topic
            # signal plus legal/detail overlap. Ingredient lists must not pass merely
            # because they contain AYUSH/formulation words.
            if topic_signal and (legal_signal or direct_overlap >= 2 or domain_signal):
                return "good"
        elif direct_overlap >= 2:
            return "good"

    if specific_topics:
        logger.info(
            "RAG_EVIDENCE_REJECTED reason=missing_specific_topic question_topics=%s "
            "best_direct_overlap=%d topic_signal=%s legal_signal=%s",
            sorted(specific_topics), best_direct_overlap, best_topic_signal, best_legal_signal,
        )
    return "weak"


def grade_kb(state: AgentState):
    if not settings.enable_evidence_grading:
        grade = _deterministic_kb_grade(state["question"], state["kb_docs"])
        if settings.rag_retrieval_debug:
            logger.info(
                "RAG_EVIDENCE_GRADE method=deterministic grade=%s question=%r retrieved_chunks=%d",
                grade,
                state.get("question", "")[:500],
                len(state.get("kb_docs", [])),
            )
        return {
            "kb_grade": grade,
            "trace": add_trace(state, f"KB evidence check → {grade.upper()} (relevance)"),
        }
    grader = llm().with_structured_output(EvidenceGrade, method="json_mode")
    context = "\n\n".join(
        f"Source: {d.metadata.get('source') or d.metadata.get('document_id', 'private KB')}\n"
        f"Domain: {d.metadata.get('domain', '')}\n"
        f"Section: {d.metadata.get('section_label', '')}\n"
        f"Evidence:\n{d.page_content}"
        for d in state["kb_docs"]
    )
    grade = grader.invoke(f"""
You grade evidence for an Ayusaarthi private knowledge base.
Question: {state['question']}
Private knowledge-base evidence:\n{context}
Return good when the evidence is relevant and supports a useful answer, even if it
comes from a legacy record with metadata such as document_id instead of a filename.
Return weak only when the retrieved evidence is clearly unrelated or cannot support
any reliable answer. JSON: {{"grade":"good"}} or {{"grade":"weak"}}.
""")
    if settings.rag_retrieval_debug:
        logger.info(
            "RAG_EVIDENCE_GRADE method=llm grade=%s question=%r retrieved_chunks=%d",
            grade.grade,
            state.get("question", "")[:500],
            len(state.get("kb_docs", [])),
        )
    return {
        "kb_grade": grade.grade,
        "llm_calls": state.get("llm_calls", 0) + 1,
        "trace": add_trace(state, f"KB evidence grade → {grade.grade.upper()}"),
    }

def after_kb(
    state: AgentState,
) -> Literal["generate_from_kb", "search_web", "insufficient"]:
    if state["kb_grade"] == "good":
        return "generate_from_kb"
    if settings.enable_web_fallback:
        return "search_web"
    return "insufficient"

def search_web(state: AgentState):
    result = web_search_tool().invoke({
        "query": f"{state['current_query']} jurisdiction: {state['jurisdiction']}"
    })
    lines, citations = [], []
    if isinstance(result, dict):
        if result.get("answer"):
            lines.append("Search answer: " + result["answer"])
        for item in result.get("results", []):
            title, url, content = item.get("title", ""), item.get("url", ""), item.get("content", "")
            lines.append(f"Title: {title}\nURL: {url}\nContent: {content}")
            citations.append({"title": title or url, "url": url, "type": "web"})
    else:
        lines.append(str(result))
    return {
        "web_results": "\n\n".join(lines),
        "citations": citations,
        "source_used": "web",
        "trace": add_trace(state, "Web fallback → Tavily search"),
    }

def grade_web(state: AgentState):
    grader = llm().with_structured_output(EvidenceGrade, method="json_mode")
    grade = grader.invoke(f"""
Question: {state['question']}
Web evidence:\n{state['web_results']}
Return good if the evidence is sufficient and directly relevant; otherwise weak.
Return valid JSON like {{"grade":"good"}}.
""")
    return {
        "web_grade": grade.grade,
        "llm_calls": state.get("llm_calls", 0) + 1,
        "trace": add_trace(state, f"Web evidence grade → {grade.grade.upper()}"),
    }

def route_after_web_search(state: AgentState) -> Literal["grade_web", "generate_from_web"]:
    if settings.enable_web_evidence_grading:
        return "grade_web"
    return "generate_from_web"

def after_web(state: AgentState) -> Literal["generate_from_web", "rewrite_query", "insufficient"]:
    if state["web_grade"] == "good":
        return "generate_from_web"
    if state.get("web_only"):
        return "insufficient"
    if state["retry_count"] < settings.max_retries:
        return "rewrite_query"
    return "insufficient"

def rewrite_query(state: AgentState):
    rewritten = llm().invoke(f"""
Rewrite this IT support question for better private knowledge retrieval and vendor web search.
Preserve intent, add useful technical keywords, do not answer, return only the query.
Question: {state['question']}
""").content.strip()
    return {
        "current_query": rewritten,
        "retry_count": state["retry_count"] + 1,
        "llm_calls": state.get("llm_calls", 0) + 1,
        "trace": add_trace(state, f"Query rewrite → {rewritten}"),
    }


def _readable_source_name(document) -> str:
    for key in ("source", "filename", "file_name", "document_name", "title"):
        source = document.metadata.get(key)
        if isinstance(source, str) and source.strip() and not re.fullmatch(r"[\w-]{20,}", source.strip()):
            return Path(source).name
    document_id = document.metadata.get("document_id")
    if isinstance(document_id, str) and document_id.strip():
        record = get_file_record(document_id)
        if record and record.get("filename"):
            return str(record["filename"])
    section = document.metadata.get("section_label")
    if isinstance(section, str) and "·" in section:
        candidate = section.rsplit("·", 1)[-1].strip()
        if candidate and not candidate.lower().startswith(("part ", "fallback")):
            return re.sub(r"[_-]+", " ", candidate).strip()
    return "Knowledge base document"


def _safe_source_component(value, metadata: dict) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    value = value.strip()
    if re.search(r"\b(?:fallback|chunk)\b", value, re.IGNORECASE):
        return ""
    if re.fullmatch(r"[\w-]{20,}", value):
        return ""
    faq_metadata = any(
        metadata.get(key)
        for key in ("faq_id", "faq_number", "faq_title", "faq_question", "is_faq")
    )
    if re.fullmatch(r"Q\d+", value, re.IGNORECASE):
        return f"FAQ {value}" if faq_metadata else ""
    return value


def _source_label(document, source_number: int) -> str:
    metadata = document.metadata or {}
    title = _safe_source_component(_readable_source_name(document), metadata)
    if title == "Knowledge base document":
        title = ""

    section = ""
    for key in ("section_label", "section", "article", "clause"):
        section = _safe_source_component(metadata.get(key), metadata)
        if section:
            break

    page = next(
        (metadata.get(key) for key in ("page", "page_number", "page_num") if metadata.get(key) is not None),
        None,
    )
    page_label = _safe_source_component(f"p. {page}", metadata) if page is not None else ""
    locators = [value for value in (section, page_label) if value]
    parts = ([title] if title else []) + locators
    return ", ".join(parts) if parts else f"Source {source_number}"


def _source_labels(documents: list) -> list[str]:
    return [
        _source_label(document, source_number)
        for source_number, document in enumerate(documents, start=1)
    ]


def _format_kb_context(documents: list, labels: list[str] | None = None) -> str:
    labels = labels if labels is not None else _source_labels(documents)
    return "\n\n".join(
        f"[Source: {label}]\n"
        f"[Domain: {(document.metadata or {}).get('domain') or 'Not specified'}]\n"
        f"{document.page_content}"
        for document, label in zip(documents, labels)
    )


def _replace_fallback_chunk_references(answer: str, documents: list, labels: list[str]) -> str:
    labels_by_order: dict[int, set[str]] = {}
    for document, label in zip(documents, labels):
        metadata = document.metadata or {}
        order = metadata.get("chunk_order", metadata.get("chunk_id"))
        if isinstance(order, int) and not isinstance(order, bool) and order > 0:
            labels_by_order.setdefault(order, set()).add(label)

    def replacement(match: re.Match) -> str:
        order = int(match.group(1))
        matches = labels_by_order.get(order, set())
        return next(iter(matches)) if len(matches) == 1 else f"Source {order}"

    return _FALLBACK_CHUNK_REFERENCE.sub(replacement, answer)


def _sanitize_citation_labels(citations: list, documents: list, labels: list[str]) -> list:
    for index, citation in enumerate(citations, start=1):
        if not isinstance(citation, dict):
            continue
        for field in ("title", "section"):
            value = citation.get(field)
            if not isinstance(value, str):
                continue
            value = _replace_fallback_chunk_references(value, documents, labels)
            if re.search(r"\b(?:fallback|chunk)\b", value, re.IGNORECASE):
                value = f"Source {index}"
            citation[field] = value
    return citations


def _source_url(document) -> str:
    drive_url = document.metadata.get("drive_url")
    if isinstance(drive_url, str) and drive_url.strip():
        return drive_url
    document_id = document.metadata.get("document_id")
    if isinstance(document_id, str) and re.fullmatch(r"[\w-]{20,}", document_id):
        record = get_file_record(document_id)
        if record and record.get("web_view_link"):
            return str(record["web_view_link"])
        return f"https://drive.google.com/file/d/{document_id}/view"
    return ""


def generate_from_kb(state: AgentState):
    documents = state["kb_docs"]
    labels = _source_labels(documents)
    context = _format_kb_context(documents, labels)
    answer = llm().invoke(f"""
You are AYUSaarthi, an authoritative but beginner-friendly multilingual assistant for
Indian intellectual-property and AYUSH legal/regulatory guidance. You are independent
and are not affiliated with the Ministry of AYUSH or the Indian Patent Office.

Answer ONLY from the supplied private knowledge-base evidence. Never use general
memory to add laws, sections, case names, forms, fees, dates, deadlines, authorities,
filing locations, statistics, or treaty requirements.

ACCURACY
1. Preserve exact Act, Rule, Regulation, Order, form, section, clause, number, date,
   place, fee, limit, and time period when it appears in the evidence.
2. State a number or date only when the evidence states it. If the evidence has
   conflicting values, say that the source is inconsistent; never choose a value
   yourself.
3. If the evidence covers only part of the question, answer that part and clearly say
   what could not be verified. If it does not support the answer, say so plainly.
4. When sources differ, prefer the more specific and newer instrument only when the
   evidence shows that it is newer or in force. Mention amendments, omissions, or
   supersession when stated. Do not call a position uncertain or likely unless the
   evidence does so.
5. Never infer a clause letter such as (p) or (k). Cite it only when that exact
   sub-clause appears in the supplied text.
6. Do not provide personal medical diagnoses, prescriptions, doses, or treatment
   choices. Redirect personal health requests to a qualified doctor or registered
   practitioner, while remaining able to explain legal and regulatory requirements.

WRITING FOR A BEGINNER
1. Write for a person with no legal, technical, or AYUSH regulatory background.
   Use short sentences, everyday words, active voice, and "you" where natural.
2. Explain each important legal, technical, or domain-specific term in one simple
   sentence the first time it appears. Include only terms relevant to this
   question. Do not define ordinary words, repeat the question, or add unsupported
   details.
3. Mark conditional requirements as "Only if applicable" and say when they apply,
   as far as the evidence states it.
4. Use clean Markdown. Present information in tables whenever it has two or more
   parts (requirements, comparisons, procedures, fields, forms, fees, time limits).
   Use plain sentences only for the short answer and for a caveat that does not
   fit in a cell. Never place HTML inside Markdown table cells.
5. Keep each table cell short (about 20 words, one idea per cell). If a table
   would need more than 5 columns, split it into two tables. Give every table a
   short bold title and clear column headers. Write an empty cell as "Not stated
   in the evidence".
6. Write table headers, labels, and the closing line in the answer language. Keep
   official names of Acts, Rules, forms, and sections exactly as they appear in
   the evidence.
7. Do not repeat the question, add a generic preamble, or use raw citation IDs.
8. End with a short "**Important:** This is general information, not legal advice."

ANSWER FORMAT
A) Simple question (one fact, or a yes/no):
   1. A 1-3 sentence plain answer.
   2. A small table: Point | Answer | Source.
   3. If you used a term a beginner would not know, add a Key terms table
      (Term | Simple meaning).
B) Moderate or complex question (requirements, procedures, comparisons, or several
   fields). Use this order:
   1. **Key terms** table (Term | Simple meaning), only terms relevant to this
      question. Skip it if there are none.
   2. **Short answer**: 2-3 plain sentences giving the main idea.
   3. **At a glance** table with columns that fit the question, for example
      Requirement | What it means | Who it applies to | Source.
   4. **Detailed numbered sections.** For requirements or procedures, use a
      numbered checklist table: # | Item | What it is | Why it is needed |
      Only if applicable? For a procedure: Step | What to do | Where or who |
      Time or fee (only if stated in the evidence).
   5. **Comparison** table, only when comparing options, with one column per option.
   6. **Not covered** table (Missing information | Where to check), only when the
      evidence leaves a gap or two sources disagree. Show both values in separate
      rows when sources are inconsistent.
   7. The closing "Important" line.

REFERENCES
- For a simple question, answer briefly; use a table if there are two or more
  distinct facts to compare.
- For a moderate or complex legal/regulatory question, always include an "At a glance"
  Markdown table, then detailed numbered sections.
- Cite each source using exactly its [Source: ...] label from the supplied evidence.
  Never cite an internal ID or a chunk label as a legal provision.
- When the evidence does not state a provision number, cite the readable document name
  without inventing one.
- Put citations in a "Source" column of the table rows they support.

JURISDICTION
- The assumed jurisdiction is {state['jurisdiction']}. If the user did not specify
  a country, India is assumed.
- Apply only rules from that jurisdiction. If the evidence is for another country,
  say that it does not answer the question for {state['jurisdiction']}.

Answer in {state['language']}.
Question: {state['question']}

Private knowledge-base evidence:
{context}
    """).content
    answer = _replace_fallback_chunk_references(answer, documents, labels)
    citations = []
    seen = set()
    for d, source_name in zip(documents, labels):
        source_key = (source_name, d.metadata.get("chunk_order"), d.metadata.get("section_label"))
        if source_key in seen:
            continue
        seen.add(source_key)
        citations.append({
            "title": source_name,
            "url": _source_url(d),
            "type": "private_kb",
            "section": "",
            "domain": d.metadata.get("domain") or "",
        })
    return {
        "answer": answer,
        "source_used": "private_kb",
        "citations": citations,
        "llm_calls": state.get("llm_calls", 0) + 1,
        "source_refinement_calls": 0,
        "trace": add_trace(state, "Answer generation → PRIVATE KB (source excerpts are original text)"),
    }

def generate_from_web(state: AgentState):
    answer = llm().invoke(f"""
You are an Ayusaarthicopilot. The private company KB was insufficient.
Answer ONLY from the web evidence below. For current legal or regulatory questions,
prefer official government, IP India, Ministry, Gazette, or regulator sources shown
in the evidence. State the source date or effective date when available. If the
evidence does not establish the rule currently in force in 2026, say that clearly
instead of presenting an older rule as current. Clearly say this is external web
information and should be verified against the official source.
Start with a brief "Key terms" section that explains the important technical or
domain-specific terms in the question in simple language, then provide the answer.
Do not define ordinary words or add unsupported details.
The assumed jurisdiction is {state['jurisdiction']}. If the user did not specify a
country, answer for India. Use another jurisdiction only when explicitly requested.
Do not mix countries or present foreign rules as Indian rules.
Answer in {state['language']}.
Question: {state['question']}\n\nWeb evidence:\n{state['web_results']}
""").content
    return {
        "answer": answer,
        "source_used": "web_search",
        "llm_calls": state.get("llm_calls", 0) + 1,
        "trace": add_trace(state, "Answer generation → WEB SEARCH"),
    }

def direct_answer(state: AgentState):
    answer = llm().invoke(
        f"""
You are a clear, accurate educational assistant. Answer the user's general question
in {state['language']} without referring to the private knowledge base.

First write a short **Key terms** section. Define only the important technical or
domain-specific terms in the question in simple language, one sentence each.
Then give the answer and a practical comparison table when the question contains
multiple concepts. Do not invent facts, do not discuss unrelated legal topics, and
do not add a generic preamble. Keep the explanation beginner-friendly.

Question: {state['question']}
"""
    ).content
    return {
        "answer": answer,
        "source_used": "direct",
        "llm_calls": state.get("llm_calls", 0) + 1,
        "trace": add_trace(state, "Direct response → no retrieval"),
    }

def out_of_scope(state: AgentState):
    return {
        "answer": (
            "I can only answer questions related to intellectual property rights "
            "(IPR), patents, trademarks, geographical indications, traditional "
            "knowledge, TKDL, and AYUSH legal or regulatory matters."
        ),
        "source_used": "out_of_scope",
        "trace": add_trace(state, "Stopped → question outside IPR scope"),
    }

def insufficient(state: AgentState):
    return {
        "answer": (
            "I couldn't find enough reliable evidence in the private knowledge base "
            "to answer confidently. Please try a more specific question or provide "
            "the relevant document."
        ),
        "source_used": "insufficient_evidence",
        "trace": add_trace(state, "Stopped → insufficient reliable evidence"),
    }

def build_graph():
    graph = StateGraph(AgentState)
    for name, fn in {
        "route_question": route_question,
        "retrieve_kb": retrieve_kb,
        "grade_kb": grade_kb,
        "search_web": search_web,
        "grade_web": grade_web,
        "rewrite_query": rewrite_query,
        "generate_from_kb": generate_from_kb,
        "generate_from_web": generate_from_web,
        "direct_answer": direct_answer,
        "out_of_scope": out_of_scope,
        "insufficient": insufficient,
    }.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "route_question")
    graph.add_conditional_edges("route_question", route_after_router, {
        "retrieve_kb": "retrieve_kb",
        "search_web": "search_web",
        "direct_answer": "direct_answer",
        "out_of_scope": "out_of_scope",
    })
    graph.add_edge("retrieve_kb", "grade_kb")
    graph.add_conditional_edges("grade_kb", after_kb, {
        "generate_from_kb": "generate_from_kb",
        "search_web": "search_web",
        "insufficient": "insufficient",
    })
    graph.add_conditional_edges("search_web", route_after_web_search, {
        "grade_web": "grade_web",
        "generate_from_web": "generate_from_web",
    })
    graph.add_conditional_edges("grade_web", after_web, {
        "generate_from_web": "generate_from_web", "rewrite_query": "rewrite_query", "insufficient": "insufficient"
    })
    graph.add_edge("rewrite_query", "retrieve_kb")
    graph.add_edge("generate_from_kb", END)
    graph.add_edge("generate_from_web", END)
    graph.add_edge("direct_answer", END)
    graph.add_edge("out_of_scope", END)
    graph.add_edge("insufficient", END)
    return graph.compile()

agent_graph = build_graph()

def ask(question: str, language: str = "English", attached_docs=None):
    initial: AgentState = {
        "question": question,
        "language": language,
        "jurisdiction": _jurisdiction_for(question),
        "current_query": question,
        "kb_docs": [],
        "attached_docs": attached_docs or [],
        "web_results": "",
        "kb_grade": "",
        "web_grade": "",
        "answer": "",
        "source_used": "",
        "web_only": False,
        "retry_count": 0,
        "trace": [],
        "citations": [],
        "llm_calls": 0,
        "source_refinement_calls": 0,
    }
    result = agent_graph.invoke(initial)
    documents = result.get("kb_docs", [])
    labels = _source_labels(documents)
    if isinstance(result.get("answer"), str):
        result["answer"] = _replace_fallback_chunk_references(
            result["answer"], documents, labels
        )
    result["citations"] = _sanitize_citation_labels(
        result.get("citations", []), documents, labels
    )
    return result
