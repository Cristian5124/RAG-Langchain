"""
Pipeline de Indexación de Documentos para RAG
Este módulo maneja la carga, división e indexación de documentos para recuperación.
"""

import os
from typing import List
import bs4
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class DocumentIndexer:
    """Maneja la carga, división e indexación de documentos para RAG."""
    
    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Inicializa el DocumentIndexer.
        
        Args:
            embedding_model: Nombre del modelo de incrustaciones de Hugging Face a usar
        """
        # Usar incrustaciones de Hugging Face (gratis, local)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.vector_store = None
        
    def load_documents_from_web(
        self, 
        urls: List[str],
        bs_classes: tuple = ("post-title", "post-header", "post-content")
    ) -> List[Document]:
        """
        Carga documentos desde URLs web.
        
        Args:
            urls: Lista de URLs web a cargar
            bs_classes: Clases de BeautifulSoup a extraer (mantiene solo estas)
            
        Returns:
            Lista de objetos Document cargados
        """
        print(f"Cargando documentos desde {len(urls)} URL(s)...")
        
        # Mantener solo clases HTML especificadas
        bs4_strainer = bs4.SoupStrainer(class_=bs_classes)
        loader = WebBaseLoader(
            web_paths=urls,
            bs_kwargs={"parse_only": bs4_strainer},
        )
        docs = loader.load()
        
        print(f"Cargados {len(docs)} documento(s)")
        print(f"Caracteres totales: {sum(len(doc.page_content) for doc in docs)}")
        
        return docs
    
    def split_documents(
        self,
        documents: List[Document],
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> List[Document]:
        """
        Divide documentos en fragmentos más pequeños.
        
        Args:
            documents: Lista de documentos a dividir
            chunk_size: Tamaño de cada fragmento en caracteres
            chunk_overlap: Superposición entre fragmentos en caracteres
            
        Returns:
            Lista de fragmentos de documentos
        """
        print(f"Dividiendo documentos (chunk_size={chunk_size}, overlap={chunk_overlap})...")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,  # Rastrear índice en documento original
        )
        
        all_splits = text_splitter.split_documents(documents)
        
        print(f"Dividido en {len(all_splits)} fragmentos")
        
        return all_splits
    
    def index_documents(self, documents: List[Document]) -> FAISS:
        """
        Indexa documentos en un almacén vectorial.
        
        Args:
            documents: Lista de fragmentos de documentos a indexar
            
        Returns:
            Almacén vectorial FAISS que contiene documentos indexados
        """
        print(f"Indexando {len(documents)} fragmentos de documentos...")
        
        # Crear almacén vectorial FAISS desde documentos
        self.vector_store = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        
        print("Indexación completa!")
        
        return self.vector_store
    
    def build_index_from_web(
        self,
        urls: List[str],
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> FAISS:
        """
        Pipeline completo: cargar, dividir e indexar documentos desde URLs web.
        
        Args:
            urls: Lista de URLs web a procesar
            chunk_size: Tamaño de cada fragmento en caracteres
            chunk_overlap: Superposición entre fragmentos en caracteres
            
        Returns:
            Almacén vectorial FAISS que contiene documentos indexados
        """
        # Cargar documentos
        docs = self.load_documents_from_web(urls)
        
        # Dividir documentos
        splits = self.split_documents(docs, chunk_size, chunk_overlap)
        
        # Indexar documentos
        vector_store = self.index_documents(splits)
        
        return vector_store
    
    def save_index(self, path: str):
        """
        Guarda el almacén vectorial en disco.
        
        Args:
            path: Ruta del directorio para guardar el índice
        """
        if self.vector_store is None:
            raise ValueError("No hay almacén vectorial para guardar. Indexa documentos primero.")
        
        self.vector_store.save_local(path)
        print(f"Índice guardado en {path}")
    
    def load_index(self, path: str) -> FAISS:
        """
        Carga un almacén vectorial desde disco.
        
        Args:
            path: Ruta del directorio desde donde cargar el índice
            
        Returns:
            Almacén vectorial FAISS cargado
        """
        self.vector_store = FAISS.load_local(
            path, 
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        print(f"Índice cargado desde {path}")
        
        return self.vector_store


if __name__ == "__main__":
    # Ejemplo de uso
    indexer = DocumentIndexer()
    
    # Indexar el post del blog "LLM Powered Autonomous Agents"
    urls = ["https://lilianweng.github.io/posts/2023-06-23-agent/"]
    vector_store = indexer.build_index_from_web(urls)
    
    # Probar recuperación
    query = "¿Qué es la Descomposición de Tareas?"
    results = vector_store.similarity_search(query, k=2)
    
    print(f"\n--- Consulta de Prueba: {query} ---")
    for i, doc in enumerate(results, 1):
        print(f"\nResultado {i}:")
        print(f"Contenido: {doc.page_content[:200]}...")
        print(f"Fuente: {doc.metadata.get('source', 'Desconocida')}")
