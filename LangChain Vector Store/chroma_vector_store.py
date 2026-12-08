# %%
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# Create LangChain documents for IPL players

doc1 = Document(
    page_content="Virat Kohli is one of the most successful and consistent batsmen in IPL history. Known for his aggressive batting style and leadership, he has been the face of Royal Challengers Bangalore for many years.",
    metadata={"team": "Royal Challengers Bangalore"}
)

doc2 = Document(
    page_content="Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians to five titles. He's known for his calm demeanor and exceptional opening batting.",
    metadata={"team": "Mumbai Indians"}
)

doc3 = Document(
    page_content="MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple IPL titles. His finishing skills, wicketkeeping, and tactical brilliance are legendary.",
    metadata={"team": "Chennai Super Kings"}
)

doc4 = Document(
    page_content="Jasprit Bumrah is considered one of the best fast bowlers in T20 cricket. Playing for Mumbai Indians, he is known for his unique action and lethal yorkers.",
    metadata={"team": "Mumbai Indians"}
)

doc5 = Document(
    page_content="Ravindra Jadeja is a dynamic all-rounder who contributes with both bat and ball. Representing Chennai Super Kings, his quick fielding and left-arm spin are vital to the team.",
    metadata={"team": "Chennai Super Kings"}
)

docs = [doc1, doc2, doc3, doc4, doc5]

vector_store = Chroma(
    embedding_function=GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"),
    persist_directory='chrome_db',
    collection_name='sample'
)

#add documents
# result = vector_store.add_documents(docs)

#view documents
# result = vector_store.get(include=['embeddings', 'documents', 'metadatas'])


#search documents
# result = vector_store.similarity_search(
#     query='Who among these are bowler',
#     k=3      #number of similar object you want to print
# )

# #search with similarity score
# result = vector_store.similarity_search_with_score(
#     query='virat kohli',
#     k=2
# )

#meta data filtering
# result = vector_store.similarity_search_with_score(
#     query="captain", 
#     filter={"team": "Chennai super kings"}
# )

updated_doc1 = Document(
    page_content="Virat Kohli, the former captain of Royal Challengers Bangalore(RCB), is renowned for his aggressive leadership and consistent batsmen in IPL history. he has been the face of Royal Challengers Bangalore for many years.",
    metadata={"team": "Royal Challengers Bangalore"}
)

# result = vector_store.update_document(document_id='c8da4e07-40e4-4905-ab6f-d64b9622e037', document=updated_doc1)

# result = vector_store.get(ids=["c8da4e07-40e4-4905-ab6f-d64b9622e037"])

# result = vector_store.delete(ids=["e8a11680-3860-478a-af42-11a4a83400c2"])

result = vector_store.get(include=['embeddings', 'documents', 'metadatas'])

print(result)
# %%
