from langchain_openai import OpenAIEmbeddings
from networkx import simrank_similarity
import numpy as np
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
load_dotenv()

# 1. Initialize Embeddings
embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=300)
documents = [
    "Virat Kohli remains a central figure in Indian cricket discussions, with fans and legends like MS Dhoni debating his potential participation in the 2027 ODI World Cup.",
    "Rohit Sharma recently served as the official ambassador for the 2026 T20 World Cup and is preparing to lead his franchise in the upcoming IPL season starting March 28.",
    "Yusuf Pathan has successfully transitioned from the cricket field to the political arena, currently serving as a Member of Parliament for the Baharampur constituency.",
    "MS Dhoni has begun active net practice in preparation for IPL 2026, while publicly advocating that age should not be a barrier for veterans like Kohli and Rohit.",
    "Irfan Pathan continues to be a prominent voice in the sport as a leading commentator and analyst, recently making headlines for his vocal support of his brother's political journey.",
    "Shreyas Iyer is focused on his return to competitive action as the captain of Punjab Kings for the 2026 IPL season following a recovery period from a serious spleen injury."
]
query = 'tell me about virat kohli'


# 2. Generate Embeddings
doc_embeddings = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)

# 3. Calculate Similarity 
# We reshape query_embedding because sklearn expects a 2D array [[...]]
scores = cosine_similarity([query_embedding], doc_embeddings)[0]

# 4. Print results nicely
print(f"Query: {query}\n")
for i, score in enumerate(scores):
    print(f"Score: {score:.4f} | Document: {documents[i][:70]}...")

print(sorted(list(enumerate(scores)), key=lambda x:x[1])) 
indexes, scores = sorted(list(enumerate(scores)), key=lambda x:x[1])

print(query)
print(documents[indexes])
simrank_similarity (scores); 