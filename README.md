# Proyecto RAG con LangChain

![Vista previa del proyecto](screenshots/image.png)

Una aplicación mínima de Generación Aumentada por Recuperación (RAG) que sigue el tutorial de LangChain. Incluye:

Pipeline de indexación (cargar → dividir → incrustar → almacenar) <br>
Cadena RAG (recuperar → prompt → llamada única al LLM) <br>
Agente RAG simple (dos pasos: proponer consulta → recuperar → responder)

Funciona local y gratis usando modelos de Hugging Face.

## Características

- Carga de documentos web con BeautifulSoup
- División en fragmentos vía `RecursiveCharacterTextSplitter`
- Almacén vectorial FAISS con incrustaciones de Sentence-Transformers
- Generación de texto local con `google/flan-t5-base`
- Dos patrones RAG: Cadena (rápida) y Agente (flexible)

## Requisitos

Python 3.10+ y acceso a internet en la primera ejecución para descargar modelos.

## Instalación

```cmd
cd c:\Users\Crisp\Downloads\rag-langchain-project
pip install -r requirements.txt
```

Si ves una advertencia sobre `USER_AGENT`, puedes configurarlo:

```cmd
set USER_AGENT=rag-langchain-demo/1.0
```

## Ejecutar

Preferido:
```cmd
python -m src.main
```

Alternativo:
```cmd
python -c "import src.main as m; m.main()"
```

## Configuración

Copia `.env.example` a `.env` y ajusta según sea necesario.

- `USER_AGENT`: Cadena opcional usada por el cargador web. Ejemplo:
  ```env
  USER_AGENT=rag-langchain-demo/1.0
  ```

Nota: El código establece un `USER_AGENT` por defecto si no se proporciona ninguno.

## Estructura del Proyecto

```
rag-langchain-project/
  README.md
  requirements.txt
  .env (opcional)
  src/
    __init__.py
    main.py        # Cadena RAG + agente RAG simple (punto de entrada)
    indexing.py    # Cargar → dividir → incrustar → FAISS
```

## Cómo Funciona

1. Indexación
   - Carga el post del blog "LLM Powered Autonomous Agents" de Lilian Weng.
   - Divide en fragmentos de ~1k caracteres con ~200 de superposición.
   - Incrusta con `sentence-transformers/all-MiniLM-L6-v2` y almacena en FAISS.

2. Cadena RAG (llamada única al LLM)
   - Recupera los k fragmentos principales para la pregunta.
   - Los inyecta en un prompt y llama a FLAN-T5 una vez.

3. Agente RAG Simple (dos pasos)
   - El LLM propone una consulta de búsqueda enfocada a partir de la pregunta del usuario.
   - Recuperamos con esa consulta y pedimos al LLM una respuesta final.

# Configuración de un Sistema RAG

Ajustes recomendados para chunking, recuperación, temperatura y
resolución de errores comunes.

------------------------------------------------------------------------

## Configuración del tamaño de los fragmentos

Ajusta cómo se dividen los documentos:

``` python
indexer.build_index_from_web(
    urls=urls,
    chunk_size=500,      # Fragmentos más pequeños
    chunk_overlap=100    # Menos superposición
)
```

------------------------------------------------------------------------

## Configuración de la recuperación

Controla cuántos documentos se recuperan:

``` python
# Cadena RAG con más contexto
chain = RAGChain(vector_store, k=6)  # Recuperar 6 fragmentos
```

En la herramienta del agente:

``` python
@tool
def retrieve_context(query: str, k: int = 4):
    # Parámetro k ajustable
    pass
```

------------------------------------------------------------------------

## Ajustes de temperatura

Controla la aleatoriedad de la respuesta:

``` python
# Más determinista
app = RAGApplication(temperature=0)

# Más creativo
app = RAGApplication(temperature=0.7)
```

------------------------------------------------------------------------