from loader import load_documents, chunk_documents
from retriever import TfidfRetriever
from llm import generate_answer
from prompts import build_fallback_prompts, build_prompt


KB_PATH = "kb"
EXIT_COMMANDS = {"exit", "quit"}


def answer_question(question: str, retrieved_chunks: list[dict]) -> str:
    try:
        return generate_answer(build_prompt(question, retrieved_chunks))
    except RuntimeError as error:
        print("\nOllama failed on the full RAG prompt. Retrying with compact context...")
        last_error = error

    for prompt in build_fallback_prompts(question, retrieved_chunks):
        try:
            return generate_answer(prompt)
        except RuntimeError as error:
            last_error = error

    raise last_error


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

        if question.lower() in EXIT_COMMANDS:
            break

        retrieved_chunks = retriever.retrieve(question, top_k=1)
        try:
            answer = answer_question(question, retrieved_chunks)
        except RuntimeError as error:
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
