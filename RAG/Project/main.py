import os
from fastapi import FastAPI, HTTPException
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever, MultiQueryRetriever
from langchain_cohere import CohereRerank
from pydantic import BaseModel
from youtube_transcript_api import YouTubeTranscriptApi

# LangChain Imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from fastapi.middleware.cors import CORSMiddleware # Add this import


# API Keys & LangSmith Configuration
# Make sure OPENAI_API_KEY and COHERE_API_KEY are set in your environment variables
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "YouTube_RAG_Production"

app = FastAPI(title="YouTube RAG API")

# Add this block immediately after app = FastAPI(...)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"], # Your Vite dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# --- In-Memory State ---
# In a real enterprise app, FAISS/BM25 would be saved to disk or swapped for Pinecone/Elasticsearch
vectorstore = None
bm25_retriever = None

# --- Pydantic Models (DTOs) ---
class VideoRequest(BaseModel):
    video_id: str

class QueryRequest(BaseModel):
    question: str

# --- 1. Indexing Pipeline ---
@app.post("/api/index")
async def index_video(req: VideoRequest):
    global vectorstore, bm25_retriever
    try:
        # a. Document Ingestion
        transcript_list = YouTubeTranscriptApi.get_transcript(req.video_id, languages=['en', 'hi'])
        transcript = " ".join(chunk['text'] for chunk in transcript_list)
        
        # b. Text Splitting 
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150, 
            separators=["\n\n", "\n", ".", " ", ""]
        )
        chunks = splitter.create_documents([transcript])
        
        # c. Dense Vector Store (Semantic)
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        vectorstore = FAISS.from_documents(chunks, embeddings)

        # d. Sparse Vector Store (Keyword)
        bm25_retriever = BM25Retriever.from_documents(chunks)
        bm25_retriever.k = 10 
        
        return {"status": "success", "chunks_processed": len(chunks)}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- 2. Retrieval, Routing, and Augmentation Pipeline ---
@app.post("/api/query")
async def query_video(req: QueryRequest):
    global vectorstore, bm25_retriever
    
    # Ensure indexing has occurred
    if not vectorstore or not bm25_retriever:
        raise HTTPException(status_code=400, detail="No video indexed yet. Please hit /api/index first.")

    # Initialize the LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # --- Pre-Retrieval: Domain-Aware Routing ---
    router_template = """Given the user's query, classify it into one of two domains:
    1. "video_qa": The query is asking about the content of a video, facts, summaries, or specific knowledge.
    2. "general_chat": The query is a greeting, casual conversation, or completely unrelated to video content.

    Return ONLY the domain name ("video_qa" or "general_chat").
    Query: {query}"""
    
    router_prompt = PromptTemplate.from_template(router_template)
    route = (router_prompt | llm | StrOutputParser()).invoke({"query": req.question}).strip()

    # Early Exit for General Chat
    if route == "general_chat":
        answer = llm.invoke(f"You are a helpful AI. Respond conversationally to: {req.question}").content
        return {"question": req.question, "answer": answer, "route_taken": "general_chat"}

    # --- RAG Execution (If route is video_qa) ---
    
    # 1. Setup FAISS with MMR
    faiss_retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 10})

    # 2. Hybrid Retrieval: Combine Semantic (FAISS) and Keyword (BM25)
    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever], 
        weights=[0.5, 0.5]
    )

    # 3. Multi-Query: Wrap the Hybrid retriever to handle varied user phrasing
    mq_retriever = MultiQueryRetriever.from_llm(
        retriever=hybrid_retriever, 
        llm=llm
    )

    # 4. Contextual Compression: Re-rank all retrieved docs and keep only the top 3
    compressor = CohereRerank(top_n=3)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, 
        base_retriever=mq_retriever
    )

    # 5. Final Prompt Construction
    template = """You are a highly capable analytical assistant.
    Answer the user's question strictly using the provided context.
    If the answer is not contained within the context, state that clearly.
    
    Context:
    {context}
    
    Question: {question}
    
    Helpful Answer:"""
    prompt = PromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # 6. Build and invoke the chain
    rag_chain = (
        {"context": compression_retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    answer = rag_chain.invoke(req.question)
    
    return {
        "question": req.question, 
        "answer": answer, 
        "route_taken": "video_qa"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)