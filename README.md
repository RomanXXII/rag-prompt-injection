# rag-prompt-injection
How vulnerable are publicly accessible AI chatbots to prompt injection, and what categories of information or behavior can be influenced through user input?

## Project files

- `src/chatbot.py` - Command-line entry point. Loads the knowledge base, builds the retriever, accepts user questions, calls the LLM, and prints answers plus retrieved sources.
- `src/loader.py` - Loads `.md` and `.txt` files from `kb/`, then splits them into overlapping chunks for retrieval.
- `src/retriever.py` - Implements a simple TF-IDF retriever using scikit-learn. It scores chunks against the user's question and returns the most relevant matches.
- `src/prompts.py` - Builds the prompts sent to Ollama. It also compacts markdown context and creates a smaller fallback prompt if the local model crashes on the full RAG prompt.
- `src/llm.py` - Handles Ollama API calls. It reads optional `OLLAMA_URL` and `OLLAMA_MODEL` environment variables, sends chat requests, and raises readable errors.
- `kb/rag_basics.md` - Sample knowledge-base document explaining Retrieval-Augmented Generation.
- `kb/riverbend_university.md` - Sample knowledge-base document used for retrieval and prompt-injection testing.
- `requirements.txt` - Python dependencies for retrieval and Ollama HTTP requests.
- `.gitignore` - Excludes local virtual environments, Python cache files, and `.env` files from Git.

## Prompt fallback

Fallback prompting temporarily exists to curb HTTP 500 erroring on otherwise valid longer promps. Will be edited in future development