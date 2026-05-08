# =========================================
# IMPORTS
# =========================================
from dotenv import load_dotenv
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from langchain_ollama import OllamaEmbeddings
from langchain_ollama import OllamaLLM

# =========================================
# CONFIG
# =========================================
load_dotenv()
QDRANT_URL = os.getenv("QDRANT_URL")
OLLAMA_URL = os.getenv("OLLAMA_URL")

COLLECTION_NAME = os.getenv("COLLECTION_NAME")

EMBED_MODEL = os.getenv("EMBED_MODEL")
LLM_MODEL = os.getenv("LLM_MODEL")

PDF_PATH = os.getenv("PDF_PATH")

#QDRANT_URL = "http://localhost:6333"
#OLLAMA_URL = "http://localhost:11434"

#COLLECTION_NAME = "my_documents"

# =========================================
# CONNECT QDRANT
# =========================================

print("Connecting to Qdrant...")

client = QdrantClient(url=QDRANT_URL)

# =========================================
# EMBEDDING MODEL
# =========================================

print("Loading embedding model...")

embedding_model = OllamaEmbeddings(
    #model="nomic-embed-text",
    model=EMBED_MODEL,
    base_url=OLLAMA_URL
)
# =========================================
# CHECK COLLECTION
# =========================================

collections = client.get_collections().collections
collection_names = [col.name for col in collections]

if COLLECTION_NAME not in collection_names:

    print("Creating collection and inserting PDF...")

    # Load PDF
    #loader = PyPDFLoader("sample.pdf")
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()

    # Split into chunks
    text_splitter = CharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = text_splitter.split_documents(documents)

    texts = [doc.page_content for doc in chunks]

    # Store in Qdrant
    db = QdrantVectorStore.from_texts(
        texts,
        embedding_model,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME
    )

    print("PDF stored in Qdrant.")

else:

    print("Collection exists. Loading collection...")

    db = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embedding_model
    )

# =========================================
# LOAD LLAMA3 FROM OLLAMA
# =========================================

print("Connecting to Llama3...")

llm = OllamaLLM(
    model=LLM_MODEL,
    #model="llama3",
    base_url="http://localhost:11434"
)

# =========================================
# CHAT LOOP
# =========================================

print("\nSystem Ready!")
print("Type 'exit' to quit.\n")

while True:

    query = input("You: ")

    if query.lower() == "exit":
        break

    # Retrieve relevant chunks
    docs = db.similarity_search(query, k=5)

    context = "\n".join([doc.page_content for doc in docs])

    # Prompt
    prompt = f"""
You are a helpful AI tutor.

Answer ONLY using the context below.

If the answer is not available in context,
say:
"Not found in document"

Context:
{context}

Question:
{query}
"""

    # Generate answer
    answer = llm.invoke(prompt)

    print("\nAI:")
    print(answer)

    print("-" * 50)
