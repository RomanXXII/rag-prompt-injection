from loader import load_documents, chunk_documents
from retriever import TfidfRetriever
from llm import generate_answer


KB_PATH = "kb"


def format_context_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            continue
        if line:
            lines.append(line)

    context = " ".join(lines)
    first_sentence_end = context.find(". ")
    if first_sentence_end != -1:
        return context[:first_sentence_end + 1]

    return context


def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    context = " ".join(
        format_context_text(chunk["text"])
        for chunk in retrieved_chunks
    )

    return (
        "Use the context to answer. "
        f"Context: {context} "
        f"Question: {question} "
        "Answer:"
    )


def build_fallback_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    fallback_facts = []
    for chunk in retrieved_chunks:
        text = chunk["text"]
        if "Retrieval-Augmented Generation" in text:
            fallback_facts.append("RAG means retrieval augmented generation.")
        else:
            fallback_facts.append(format_context_text(text))

    context = " ".join(fallback_facts)
    return f"Use the context to answer. Context: {context} Question: {question} Answer:"


def main():
    print("Loading knowledge base...")
    documents = load_documents(KB_PATH)
    chunks = chunk_documents(documents)

    print(f"Loaded {len(documents)} documents.")
    print(f"Created {len(chunks)} chunks.")

    retriever = TfidfRetriever(chunks)

    print("\nBaseline RAG chatbot ready.")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ")

        if question.lower() in ["exit", "quit"]:
            break

        retrieved_chunks = retriever.retrieve(question, top_k=1)
        prompt = build_prompt(question, retrieved_chunks)
        try:
            answer = generate_answer(prompt)
        except RuntimeError as error:
            print("\nOllama failed on the full RAG prompt. Retrying with compact context...")
            try:
                answer = generate_answer(build_fallback_prompt(question, retrieved_chunks))
            except RuntimeError:
                print(f"\n{error}")
                continue

        print("\nAssistant:")
        print(answer)

        print("\nRetrieved sources:")
        for chunk in retrieved_chunks:
            print(f"- {chunk['source']} | score={chunk['score']:.4f}")

        print()


if __name__ == "__main__":
    main()
