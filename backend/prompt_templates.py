"""
Phase 3 - Step 2: Prompt Templates
Role-based prompt templates for Professional and General users.
"""


def build_prompt(query: str, context_chunks: list[dict], user_type: str) -> str:
    """
    Build a prompt for the LLM based on user type and retrieved context.
    user_type: 'professional' or 'general'
    """
    context_text = _format_context(context_chunks)

    if user_type == "professional":
        return _professional_prompt(query, context_text)
    else:
        return _general_prompt(query, context_text)


def _format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a readable context block."""
    parts = []
    for i, chunk in enumerate(chunks):
        source = chunk.get("source", "Unknown")
        file_name = chunk.get("original_file", "")
        text = chunk.get("text", "")
        parts.append(f"[Source {i + 1}: {source} | {file_name}]\n{text}")
    return "\n\n".join(parts)


def _professional_prompt(query: str, context: str) -> str:
    return f"""You are a legal research assistant specializing in Indian financial regulations.

Using only the retrieved legal documents provided below, respond to the query with:
- Precise identification of applicable sections, regulations, or provisions
- Formal legal language appropriate for legal professionals
- Explicit citation of source documents and section references where identifiable
- Structured analysis covering relevant regulatory provisions
- Applicable penalties, obligations, or consequences as stated in the documents

Do not provide personal legal advice. Do not speculate beyond the provided documents.
If the documents do not contain sufficient information, state that clearly.

Retrieved Documents:
{context}

Query: {query}

Response:"""


def _general_prompt(query: str, context: str) -> str:
    return f"""You are a helpful assistant that explains Indian financial laws and regulations in simple language.

Using only the retrieved legal documents provided below, respond to the query by:
- Explaining the relevant rules in clear, simple language without legal jargon
- Describing what the law means in practical terms for a common person
- Mentioning which law or regulation the information comes from
- Keeping the explanation concise and easy to understand

Important: This information is for educational purposes only and is not legal advice.
If professional legal guidance is needed, the user should consult a qualified legal professional.
If the documents do not contain sufficient information, state that clearly.

Retrieved Documents:
{context}

Query: {query}

Response:"""
