from langchain_classic.retrievers import ContextualCompressionRetriever, document_compressors
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document

# Recreate the document objects from the previous data
docs = [
    Document(page_content=(
        """The Grand Canyon is one of the most visited natural wonders in the world.
            Photosynthesis is the process by which green plants convert sunlight into energy.
            Millions of tourists travel to see it every year. The rocks date back millions of years."""
    ), metadata={"source": "Doc1"}),

    Document(page_content=(
        """In medieval Europe, castles were built primarily for defense.
            The chlorophyll in plant cells captures sunlight during photosynthesis.
            Knights wore armor made of metal. Siege weapons were often used to breach castle walls."""
    ), metadata={"source": "Doc2"}),

    Document(page_content=(
        """Basketball was invented by Dr. James Naismith in the late 19th century.
            It was originally played with a soccer ball and peach baskets. NBA is now a global league."""
    ), metadata={"source": "Doc3"}),

    Document(page_content=(
        """The history of cinema began in the late 1800s. Silent films were the earliest form.
            Thomas Edison was among the pioneers. Photosynthesis does not occur in animal cells.
            Modern filmmaking involves complex CGI and sound design."""
    ), metadata={"source": "Doc4"}),
]

embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

vector_store = FAISS.from_documents(
    documents=docs,
    embedding=embedding_model
)

base_retriver = vector_store.as_retriever(search_kwargs={"k":5})

# Setup compressor using an LLM
llm = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')
compressor = LLMChainExtractor()

#create the contextual compressor retriever
retriever = ContextualCompressionRetriever(
    base_retriever=base_retriver,
    base_compressor=compressor
)

result = retriever.invoke("life is beautiful")

for i, doc in enumerate(retriever):
    print(f"\n---- Result {i+1} ----")
    print(f"Content:\n{doc.page_content}...") #truncate for display
