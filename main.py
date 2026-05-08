# STEP 1: Import libraries
#from langchain.document_loaders import PyPDFLoader
from langchain_community.document_loaders import PyPDFLoader
#from langchain.text_splitter import CharacterTextSplitter
from langchain_text_splitters import CharacterTextSplitter
#from langchain.vectorstores import FAISS
#from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient
#from sentence_transformers import SentenceTransformer
from langchain_community.embeddings import HuggingFaceEmbeddings

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# STEP 2: Load PDF
print("Loading PDF...")
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

# STEP 3: Split into chunks
print("Splitting text...")
text_splitter = CharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)
chunks = text_splitter.split_documents(documents)

# STEP 4: Create embeddings
print("Creating embeddings...")
#embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# Convert text chunks into embeddings
texts = [doc.page_content for doc in chunks]
#embeddings = embedding_model.encode(texts)

# STEP 5: Store in FAISS
print("Storing in Qdrant...")
#db = FAISS.from_texts(texts, embedding_model)
client = QdrantClient(host="localhost", port=6333)

db = Qdrant.from_texts(
    texts,
    embedding_model,
    url="http://localhost:6333",
    collection_name="my_documents"
)

# STEP 6: Load LLM (CPU)
print("Loading LLM...")
#model_name = "google/flan-t5-small"
model_name = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# STEP 7: Ask questions loop
print("\nSystem ready! Ask questions (type 'exit' to quit)\n")

while True:
    query = input("You: ")
    
    if query.lower() == "exit":
        break

    # STEP 8: Retrieve relevant chunks
    docs = db.similarity_search(query, k=5)
    
    context = "\n".join([doc.page_content for doc in docs])

    # STEP 9: Create prompt
    prompt = f"""
    You are a helpful tutor. Answer ONLY using the context below.
    If the answer is not in the context, say: "Not found in document".

    Context:
    {context}

    Question:
    {query}
    """

    # STEP 10: Generate answer
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=150
    )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print("\nAI:", answer)
    print("-" * 50)
