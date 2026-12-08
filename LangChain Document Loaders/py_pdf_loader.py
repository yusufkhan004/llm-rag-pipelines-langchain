from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('Java_70_sheet.pdf')

doc = loader.load()

print(doc)

print(doc[0].page_content)
print(doc[0].metadata)