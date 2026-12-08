from langchain_classic.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Sample documents
docs = [
    Document(page_content="LangChain makes it easy to work with LLMs."),
    Document(page_content="LangChain is used to build LLM based applications."),
    Document(page_content="Chroma is used to store and search document embeddings."),
    Document(page_content="Embeddings are vector representations of text."),
    Document(page_content="MMR helps you get diverse results when doing similarity search."),
    Document(page_content="LangChain supports Chroma, FAISS, Pinecone, and more."),
]

#intialize google embedding
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

#create the FAISS vectore store (another vector store from facebook) from documents
vector_store = FAISS.from_documents(
    embedding=embedding_model,
    documents=docs
)

# Enable MMR in retrivers

retriver = vector_store.as_retriever(
    search_type = 'mmr',    #<---- This enables MMR
    search_kwargs = {'k':3, "lambda_mult": 0.5}    #<-- k= top results, lambda_mult = relevace-diversity balance
)

#lambda_mult value ranges from 0 to 1 and 
# if lambda_mult = 1 -> mmr will behave just like a normal similarity search 
# if lambda_mult = 0 -> very diverse result 

query = 'What is langchain?'
result = retriver.invoke(query)
print(result)

for i, doc in enumerate(result):
    print(f"\n---- Result {i+1} ----")
    print(f"Content:\n{doc.page_content}...") #truncate for display