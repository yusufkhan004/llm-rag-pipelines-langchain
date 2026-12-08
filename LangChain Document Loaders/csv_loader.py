from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path='existingportfolio.csv')

doc = loader.load()

print(len(doc))
print(doc[1])
print(doc[1].metadata)