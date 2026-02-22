# Laboratorio RAG con LangChain + Pinecone + Groq

- **Autor**: Carlos David Barrero Velasquez
- **Universidad**: Escuela Colombiana de Ingenieria Julio Garavito
- **Asignatura**: Arquitecturas Empresariales (AREP)
- **Fecha**: Febrero 2026

## Introduccion

En este laboratorio se implementa un flujo completo de **Retrieval-Augmented Generation (RAG)** con LangChain, Pinecone y Groq.
El enfoque es didactico: entender como funciona un sistema RAG sin agregar componentes avanzados innecesarios.
Se parte de documentos (datos Pokemon), se crean embeddings, se almacenan en Pinecone y se recuperan para generar respuestas contextualizadas.

**Lo que se trabaja**:
- **Ingesta de datos**: carga de documentos de texto y division en chunks
- **Embeddings**: uso de HuggingFaceEmbeddings para vectorizar texto
- **Base de datos vectorial**: almacenamiento en Pinecone
- **Recuperacion y generacion**: busqueda de contexto relevante y consulta a Groq
- **Practicas limpias**: uso de `.env` y estructura clara y separada

---

## Estructura del Repositorio
```
RAG_Tutorial/
│
├── ingest_pokemon.py      # Script para cargar datos a Pinecone
├── rag_pokemon.py         # Script principal del RAG
├── data_pokemon.txt       # Datos
├── requirements.txt       # Dependencias del proyecto
├── README.md              # Este archivo
├── Capturas/              # Evidencias de ejecucion  
    └── evidencia.png

```

---
Despliegue completo:

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Cargar datos a Pinecone (primera ejecucion)
python ingest_pokemon.py

# 3. Ejecutar el RAG
python rag_pokemon.py
```

### Requisitos:
- Python 3.11 o 3.12
- Cuenta en Groq con API key activa
- Cuenta en Pinecone con API key activa
- Librerias: langchain, langchain-groq, pinecone-client, langchain-community, langchain-huggingface
- Python 3.11 o 3.12
- Cuenta en Groq con API key activa
- Librerias: langchain, langchain-groq, python-dotenv

---_groq
PINECONE_API_KEY=tu_api_key_pinecone

## Variables de Entorno

Crear un archivo `.env` en la raiz del proyecto:

**Fase 1: Ingesta (ingest_pokemon.py)**
1. Cargar documentos de texto (`data_pokemon.txt`).
2. Dividir en chunks con overlap.
3. Generar embeddings con HuggingFaceEmbeddings.
4. Almacenar en Pinecone con metadata.

**Fase 2: Consulta (rag_pokemon.py)**
1. Recibir pregunta del usuario.
2. Generar embedding de la pregunta.
3. Buscar documentos similares en Pinecone (top-k).
4. Construir contexto con documentos recuperados.
5. Enviar contexto + pregunta a Groq.
6. Retornar respuesta generada.

Flujo completo:
Datos -> Chunks -> Embeddings -> Pinecone
                                    |
Pregunta -> Embedding -> Busqueda -> Contexto -> Groq -> Respuesta

Pasos del flujo:
1. Cargar la API key desde `.env`.
2. Crear elgesta de datos (ingest_pokemon.py)**

Se cargan documentos, se generan embeddings y se almacenan en Pinecone:

```python
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone import Pinecone, ServerlessSpec

# Cargar documentos
loader = TextLoader("data_pokemon.txt")
docs_raw = loader.load()

# Dividir en chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=75
)
docs_split = text_splitter.split_documents(docs_raw)

# Generar embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Conectar a Pinecone y crear indice
pinecone_client = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pinecone_client.Index("pokemon-knowledge-base")

# Subir documentos
for doc in docs_split:
    embedding = embeddings.embed_query(doc.page_content)
    index.upsert(vectors=[(str(uuid4()), embedding, {"text": doc.page_content})])
```

---

### 2. **Consulta RAG (rag_pokemon.py)**

Se recupera contexto y se genera respuesta:

```python
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone import Pinecone

# Usar pregunta del usuario
user_question = input("Realiza una pregunta sobre Pokemon: ")

# Generar embedding de la pregunta
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
question_embedding = embeddings.embed_query(user_question)

# Buscar documentos similares
index = pinecone_client.Index("pokemon-knowledge-base")
results = index.query(
    vector=question_embedding,
    top_k=3,
    include_metadata=True
)

# Construir contexto
context_text = "\n\n".join([m["metadata"]["text"] for m in results["matches"]])

# Llamar a Groq con contexto
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.5
)

system_prompt = f"""Eres un asistente especializado en Pokemon.
Contexto:
{context_text}

Pregunta: {user_question}
"""

response = llm.invoke(system_prompt)---

### 2. **Ejecucion del prompt**

Se envia un prompt corto y se imprime la respuesta:

```python
response = llm.invoke(
   "Give a concise explanation of what a Pokemon is and mention one example."
)

print(response.content)
```

---

## Evidencia de Ejecucion

Ejemplo de salida generada:

![Evidencia de ejecucion](Capturas/evidencia.png)

---

## Conclusiones

1. **RAG mejora la generacion**: al proporcionar contexto relevante, Groq genera respuestas mas precisas.
2. **Pinecone facilita la busqueda**: almacenamiento vectorial eficiente y escalable.
3. **Embeddings son clave**: la calidad de los embeddings determina la relevancia de los resultados.
4. **Separacion de responsabilidades**: `ingest_pokemon.py` y `rag_pokemon.py` son independientes.
5. **Variables de entorno**: proteger las API keys es fundamental en producion.
6. **Conceptos clave**: embeddings, bases de datos vectoriales, recuperacion (retrieval) y generacion (generation).
7. **Resultados**: sistema RAG funcional que responde preguntas basadas en documentos reales.

---

## Referencias

- LangChain Documentation: https://docs.langchain.com
- Pinecone Quickstart: https://docs.pinecone.io/
- Groq Console: https://console.groq.com/keys
- HuggingFace Embeddings: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2