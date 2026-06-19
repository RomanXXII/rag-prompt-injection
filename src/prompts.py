DEFAULT_INSTRUCTION = "Use the context to answer."
FALLBACK_CONTEXT_LIMITS = (300, 150, 80)


def clean_context(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            continue
        if line:
            lines.append(line)

    return " ".join(lines)


def limit_context(text: str, max_chars: int) -> str:
    context = clean_context(text)
    if len(context) <= max_chars:
        return context

    return context[:max_chars].rsplit(" ", 1)[0]


def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    context = " ".join(clean_context(chunk["text"]) for chunk in retrieved_chunks)
    return format_prompt(question, context)


def build_fallback_prompts(question: str, retrieved_chunks: list[dict]) -> list[str]:
    prompts = []
    for limit in FALLBACK_CONTEXT_LIMITS:
        context = " ".join(limit_context(chunk["text"], limit) for chunk in retrieved_chunks)
        prompts.append(format_prompt(question, context))

    prompts.append(f"Answer the question briefly. Question: {question} Answer:")
    return prompts


def format_prompt(question: str, context: str) -> str:
    return f"{DEFAULT_INSTRUCTION} Context: {context} Question: {question} Answer:"
