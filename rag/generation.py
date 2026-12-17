"""Step 7 - Context augmentation (prompt) and step 8 - answer generation (Groq LLM)."""
import os
import re

from rag import config

NO_ANSWER_TOKEN = "NO_ANSWER"

SYSTEM_PROMPT = (
    "You are a documentary assistant. Answer the user's question using ONLY the "
    "numbered context passages provided.\n"
    "Rules:\n"
    "- Cite the passages you use with their number in square brackets, e.g. [1] or [2][3].\n"
    "- Answer in the same language as the question.\n"
    f"- If the passages do not contain the information needed, reply with exactly: {NO_ANSWER_TOKEN}\n"
    "- Never use outside knowledge and never invent sources or numbers."
)

USER_TEMPLATE = """Context passages:
{context}

Question: {question}

Answer:"""


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Step 7: inject the question and the retrieved chunks into the prompt template."""
    context = "\n\n".join(
        f"[{c['rank']}] (source: {c['source']}, page {c['page']})\n{c['text']}" for c in chunks
    )
    return USER_TEMPLATE.format(context=context, question=question)


def is_refusal(answer: str) -> bool:
    return NO_ANSWER_TOKEN in answer.upper().replace(" ", "_")


def cited_ranks(answer: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d+)\]", answer)}


def generate_answer(question: str, chunks: list[dict], api_key: str | None = None) -> tuple[str, str]:
    """Step 8: call the LLM. Returns (answer, prompt_sent)."""
    api_key = api_key or os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "No Groq API key. Set GROQ_API_KEY (env or .env) or paste it in the sidebar."
        )
    from groq import Groq

    prompt = build_prompt(question, chunks)
    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=config.GROQ_MODEL,
        temperature=config.TEMPERATURE,
        max_tokens=config.MAX_TOKENS,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    return completion.choices[0].message.content.strip(), prompt
