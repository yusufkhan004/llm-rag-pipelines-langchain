from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()

prompt = PromptTemplate(
    template='Generate 5 interesting facts about {topic}',
    input_variables=['topic'],
)

model = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'topic': 'black hole'})

print(result)

# you can also visualize your chain using this code
chain.get_graph().print_ascii()