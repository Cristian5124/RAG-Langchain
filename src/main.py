"""
Aplicación RAG - Implementación completa siguiendo el tutorial de LangChain
Incluye tanto el Agente RAG como la Cadena RAG.
"""

import os
try:
    from indexing import DocumentIndexer
except ImportError:
    # Fallback if running from project root with package import
    from src.indexing import DocumentIndexer
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from dotenv import load_dotenv
from typing import Callable

load_dotenv()

# Set a default user agent to avoid warnings when scraping
if not os.environ.get("USER_AGENT"):
    os.environ["USER_AGENT"] = "rag-langchain-demo/1.0 (+https://example.com)"


# ============================================================================
# 1. INDEXING - Load, Split, Store
# ============================================================================

def build_index():
    """Build the document index (Indexing pipeline)."""
    print("="*70)
    print("PASO 1: INDEXACIÓN")
    print("="*70)
    
    indexer = DocumentIndexer()
    urls = ["https://lilianweng.github.io/posts/2023-06-23-agent/"]
    vector_store = indexer.build_index_from_web(urls)
    
    return vector_store


# ============================================================================
# 2. RAG AGENT - Tool-based retrieval with multi-step reasoning
# ============================================================================

def create_simple_rag_agent(vector_store, llm):
    """Create a simple two-step ReAct-style RAG agent compatible with text LLMs.

    Step 1: LLM proposes a focused search query based on the user question.
    Step 2: We retrieve context and ask the LLM for a final answer using that context.
    """

    search_prompt = PromptTemplate.from_template(
        """
You help answer questions using a search tool over a blog post.
Given the user question, propose a short, precise search query.
Return only the query text, no quotes, no extra words.

Question: {question}

Search query:
"""
    )

    answer_prompt = PromptTemplate.from_template(
        """
You are a helpful assistant. Use the provided context to answer the question concisely.
If the context is insufficient, say you are unsure.

Question: {question}

Context:
{context}

Final answer:
"""
    )

    parser = StrOutputParser()

    def run(question: str) -> str:
        query = (search_prompt | llm | parser).invoke({"question": question}).strip()
        retrieved = vector_store.similarity_search(query, k=3)
        # Truncar contexto combinado para reducir la longitud de entrada para modelos pequeños
        context = "\n\n".join(doc.page_content for doc in retrieved)[:1800]
        answer = (answer_prompt | llm | parser).invoke({"question": question, "context": context}).strip()
        return answer

    return run


def test_rag_agent(run_agent):
    """Test the simple RAG agent."""
    print("\n" + "="*70)
    print("PASO 2: AGENTE RAG (Razonamiento multi-paso)")
    print("="*70)
    
    query = (
        "What is the standard method for Task Decomposition? "
        "Once you get the answer, look up common extensions of that method."
    )
    
    print(f"\nConsulta: {query}\n")
    print("Agente trabajando...\n")
    answer = run_agent(query)
    print(f"Respuesta: {answer}\n")


# ============================================================================
# 3. RAG CHAIN - Simple two-step: retrieve then generate
# ============================================================================

def create_rag_chain(vector_store, llm):
    """Create simple RAG chain (fast, single LLM call)."""
    
    def format_docs(docs):
        # Limitar el tamaño del contexto para evitar exceder los límites de entrada de modelos pequeños
        joined = "\n\n".join(doc.page_content for doc in docs)
        return joined[:1800]
    
    # Plantilla de prompt
    template = """Responde la pregunta basada en el contexto a continuación.

Context: {context}

Question: {question}

Answer:"""
    
    prompt = PromptTemplate.from_template(template)
    
    # Create retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    
    # Construir cadena: recuperar -> formatear -> prompt -> llm -> parse
    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain


def test_rag_chain(chain):
    """Test the RAG chain."""
    print("\n" + "="*70)
    print("PASO 3: CADENA RAG (Llamada rápida, única al LLM)")
    print("="*70)
    
    questions = [
        "What is task decomposition?",
        "What are the key components of an LLM-powered autonomous agent?"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\nPregunta {i}: {question}")
        print("-" * 70)
        answer = chain.invoke(question)
        print(f"Respuesta: {answer}\n")


# ============================================================================
# MAIN - Complete RAG Application
# ============================================================================

def main():
    """Complete RAG implementation following LangChain tutorial."""
    
    print("="*70)
    print("RAG APPLICATION - Following LangChain Tutorial")
    print("="*70)
    print("\nEsta implementación incluye:")
    print("  1. Indexación (Cargar -> Dividir -> Almacenar)")
    print("  2. Agente RAG (Razonamiento multi-paso con herramientas)")
    print("  3. Cadena RAG (Recuperación+generación en una sola llamada)")
    print("="*70)
    
    # Construir índice
    vector_store = build_index()
    
    # Cargar LLM local
    print("\n" + "="*70)
    print("Cargando LLM Local (google/flan-t5-base)")
    print("="*70)
    
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256
    )
    
    llm = HuggingFacePipeline(pipeline=pipe)
    print("LLM cargado exitosamente\n")
    
    # Crear y probar Cadena RAG (más simple, rápida)
    chain = create_rag_chain(vector_store, llm)
    test_rag_chain(chain)
    
    # Crear y probar Agente RAG (más flexible, compatible con HF pipeline)
    agent_runner = create_simple_rag_agent(vector_store, llm)
    test_rag_agent(agent_runner)
    
    print("="*70)


if __name__ == "__main__":
    main()
