from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

#step 1: Your source documents
documents = [
    Document(page_content="LangChain helps developers build LLM applications easily."),
    Document(page_content="Chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high-dimensional vectors."),
    Document(page_content="OpenAI provides powerful embedding models."),
]

#Step 2: Initialize the embedding model
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

# Step 3: Create Chroma vector store in memory
vector_store = Chroma.from_documents(
    embedding=embedding_model,
    documents = documents,
    collection_name='my_collection'
)

# Step 4: Convert Chroma vectorstore into retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 2})

query = "What is the Langchain?"
result = retriever.invoke(query)
# print(result)

for i, doc in enumerate(result):
    print(f"\n---- Result {i+1} ----")
    print(f"Content:\n{doc.page_content}...") #truncate for display

