from langchain_community.document_loaders import WebBaseLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

prompt = PromptTemplate(
    template='Answer the following \n {question} from the following text \n {text}',
    input_variables=['question','text']
)

url = 'https://www.bbc.com/news'

loader = WebBaseLoader(url)
doc = loader.load()


# print(doc) #you get the single doc
# print(doc[0].page_content)
# print(doc[0].metadata)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'question': 'what is the latest new about war in 2 sentences?','text' : doc[0].page_content})

print(result)



