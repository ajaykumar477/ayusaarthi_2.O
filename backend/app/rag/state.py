from typing import List, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_core.documents import Document

class RouteDecision(BaseModel):
    route: Literal["kb", "web", "direct", "out_of_scope"] = Field(
        description="kb for indexed IPR evidence, web for current IPR facts, direct for greetings, out_of_scope for unrelated topics"
    )

class EvidenceGrade(BaseModel):
    grade: Literal["good", "weak"] = Field(description="Whether evidence is sufficient to answer")

class AgentState(TypedDict):
    question: str
    language: str
    jurisdiction: str
    current_query: str
    kb_docs: List[Document]
    attached_docs: List[Document]
    web_results: str
    kb_grade: str
    web_grade: str
    answer: str
    source_used: str
    web_only: bool
    retry_count: int
    trace: List[str]
    citations: List[dict]
    llm_calls: int
    source_refinement_calls: int
