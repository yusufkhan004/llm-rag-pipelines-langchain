from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

prompt = PromptTemplate(
    template='Write a joke about the {topic}',
    input_variables=['topic']
)

parser = StrOutputParser()

# chain = RunnableSequence(prompt, model, parser)
# result = chain.invoke({'topic': 'The black hole'})

# print(result)

prompt2 = PromptTemplate(
    template='Explin the following joke - {text}',
    input_variables=['text']
)

chain2 = RunnableSequence(prompt | model | parser | prompt2 | model | parser)

result1 = chain2.invoke({'topic':'Donald Trump being in the Epstien files'})
print(result1)