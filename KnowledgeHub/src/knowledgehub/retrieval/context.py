"""Build document metadata filters and resolve conversational follow-ups."""

from langchain_core.output_parsers import StrOutputParser
from knowledgehub.guardrails.validators import allowed_source_types_for_role
from knowledgehub.services.retry import invoke
from langchain_core.prompts import ChatPromptTemplate

def search_filters(source_types=None, department=None, effective_date=None, version=None, filename=None, page=None, role=None):
    """Build metadata filters, intersecting source_types with role-based access when role is provided."""
    effective_source_types = list(source_types) if source_types else None
    if role is not None:
        allowed = allowed_source_types_for_role(role)
        if effective_source_types is None:
            effective_source_types = list(allowed)
        else:
            effective_source_types = [st for st in effective_source_types if st in allowed]
            if not effective_source_types:
                raise PermissionError(f"Role '{role}' cannot access requested source_types.")

    terms = []
    if filename:
        terms.append({"filename": filename})
    if page is not None:
        terms.append({"page": page})
    if effective_source_types:
        terms.append({"source_type": {"$in": effective_source_types}})
    for field, value in [("department", department), ("effective_date", effective_date), ("version", version)]:
        if value is not None:
            terms.append({field: str(value)})
    if not terms:
        return None
    return terms[0] if len(terms) == 1 else {"$and": terms}


def standalone_question(model, earlier_questions, question):
    if model is None:
        return question
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Rewrite the latest question for document search. Fix obvious spelling typos "
         "and resolve references using earlier conversation turns when needed. "
         "Preserve the topic and conditions; do not answer."),
        ("human", "Earlier questions: {history}\nLatest question: {question}"),
    ])
    chain = prompt | model | StrOutputParser()
    return invoke(chain.invoke, {"history": earlier_questions or [], "question": question}).strip() or question
