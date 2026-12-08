from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_experimental.text_splitter import SemanticChunker

# 1. Initialize the Embedding model strictly for the chunker
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

sample = """
    Farmers were working hard in the fields, preparing the soil and planting seeds for the next season. 
    The sun was bright, and the air smelled of earth and fresh grass. 
    The Indian Premier League (IPL) is the biggest cricket league in the world. 
    People all over the world watch the matches and cheer for their favourite teams.

    Terrorism is a big danger to peace and safety. 
    It causes harm to people and creates fear in cities and villages. When such attacks happen, they leave behind pain and sadness. 
    To fight terrorism, we need strong laws, alert security forces, and support from people who care about peace and safety.
"""

# 2. Use the embeddings inside your existing SemanticChunker structure

# 3. Initialize the SemanticChunker with the correct variable name
text_splitter = SemanticChunker(
    embeddings, 
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=0.3
)
# text_splitter = SemanticChunker(embeddings)
chunks = text_splitter.split_text(sample)

# 3. Initialize your Chat model strictly for generating responses later
llm = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

print(f"Total chunks created: {len(chunks)}")
print("---")
for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}:\n{chunk}\n")