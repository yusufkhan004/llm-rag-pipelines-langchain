from langchain_community.document_loaders import TextLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

# print(doc)
# print(type(doc))
# print(len(doc))
# print(doc[0])
# print(type(doc[0]))
# print(doc[0].page_content)
# print(doc[0].metadata)

prompt = PromptTemplate(
    template='Write a summary for the following poem - {poem}',
    input_variables=['poem']
)

parser = StrOutputParser()


loader = TextLoader('poetry.txt', encoding='utf-8') #document loader object
doc = loader.load()

chain = prompt | model | parser

result = chain.invoke({'poem' : doc[0].page_content})

print(result)

