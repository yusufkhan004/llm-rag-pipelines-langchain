from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

topic = PromptTemplate(
    template='Generate the details report on the {topic}',
    input_variables=['topic']
)

report = PromptTemplate(
    template='Generate 5 point summary from the following text \n {text}',
    input_variables=['text']
)
 
parser = StrOutputParser()
chain = topic | model | parser | report | model | parser

summary = chain.invoke({'topic':'The black hole'})

print(summary)

chain.get_graph().print_ascii()