from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path='books', 
    glob = '*.pdf',
    loader_cls=PyPDFLoader)

doc = loader.lazy_load()

# print(len(doc))
# print(doc[0].page_content)
# print(doc[0].metadata)

for document in doc:
    print(document.metadata)