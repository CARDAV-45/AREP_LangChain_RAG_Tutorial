import os
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

pinecone_client = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pinecone_client.Index("pokemon-knowledge-base")

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.5,
    api_key=os.getenv("GROQ_API_KEY")
)

user_question = input("Realiza una pregunta sobre Pokemon: ")

question_embedding = embeddings.embed_query(user_question)

results = index.query(
    vector=question_embedding,
    top_k=3,
    include_metadata=True
)

context_parts = []
for match in results["matches"]:
    context_parts.append(match["metadata"]["text"])

context_text = "\n\n".join(context_parts)

system_prompt = f"""Eres un asistente especializado en Pokemon.
Usa el siguiente contexto para responder la pregunta del usuario.
Si la informacion no esta disponible, indicalo claramente.

Contexto:
{context_text}

Pregunta:
{user_question}

Respuesta:
"""

llm_response = llm.invoke(system_prompt)

print("\n" + "="*60)
print("RESPUESTA GENERADA:")
print("="*60)
print(llm_response.content)
print("="*60)
