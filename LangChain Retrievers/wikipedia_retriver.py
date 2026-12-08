from langchain_community.retrievers import WikipediaRetriever

#intitialize the retriver (optional: set language and top_k)
retriever = WikipediaRetriever(top_k_results=2, lang="en")


#Define your query
query = "the geopolitical history of india and pakistan from perspective of chineses"

#Get relevant wikipedia docuemnt
docs = retriever.invoke(query)

# print(docs)

#print retrived content
for i, doc in enumerate(docs):
    print(f"\n---- Result {i+1} ----")
    print(f"Content:\n{doc.page_content}...") #truncate for display

