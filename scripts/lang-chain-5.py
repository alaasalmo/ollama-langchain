from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import chromadb

# --- Setup remote Chroma client ---
#chroma_client = chromadb.HttpClient(host="127.0.0.1", port=8000)
chroma_client = chromadb.HttpClient(host="chromadb-service-internal", port=8000)


# Embeddings (embedding model from Ollama)
#embeddings = OllamaEmbeddings(model="llama3", base_url="http://127.0.0.1:11434")
embeddings = OllamaEmbeddings(model="llama3", base_url="http://ollama-service-internal:11434")

# --- Create / load collection via LangChain wrapper ---
vectorstore = Chroma(
    client=chroma_client,
    collection_name="my_docs",
    embedding_function=embeddings,
)

# --- Add documents ---
docs = [
    "The Eiffel Tower is located in Paris, France.",
    "The Great Wall of China is over 13,000 miles long.",
    "Canada is located in North America and its capital is Ottawa."
]
vectorstore.add_texts(docs)

# --- LLM for answering ---
#llm = Ollama(model="llama3", base_url="http://127.0.0.1:11434")
llm = Ollama(model="llama3", base_url="http://ollama-service-internal:11434")

# --- RetrievalQA Chain ---
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    chain_type="stuff"
)

# --- Run query ---
query = "Where is Canada map location?"
result = qa_chain.invoke({"query": query})

print("Q:", query)
print("A:", result["result"])
