import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

loader = TextLoader("data_pokemon.txt")
docs_raw = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=75
)

docs_split = text_splitter.split_documents(docs_raw)

print(f"Documents loaded and split into {len(docs_split)} chunks")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embeddings model initialized")

pinecone_client = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

index_name = "pokemon-knowledge-base"

existing_indexes = [idx["name"] for idx in pinecone_client.list_indexes()]

if index_name not in existing_indexes:
    pinecone_client.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )
    print(f"Created index: {index_name}")

index = pinecone_client.Index(index_name)

print("Uploading documents to Pinecone...")

for i, doc in enumerate(docs_split):
    embedding = embeddings.embed_query(doc.page_content)
    index.upsert([(str(i), embedding, {"text": doc.page_content})])
    if (i + 1) % 10 == 0:
        print(f"  Uploaded {i + 1}/{len(docs_split)} documents")

print("Pokemon knowledge base successfully loaded into Pinecone.")
