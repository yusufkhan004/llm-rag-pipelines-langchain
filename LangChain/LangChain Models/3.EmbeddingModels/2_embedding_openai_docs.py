from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

documents = [
    "Mumbai is economical capital of india",
    "Delhi is the capital of india",
    "mumbai is the caital of maharashtra"
]

embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)
result = embedding.embed_documents(documents)
print(str(result))
