#topic -> joke &  explanation

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

jokeprompt = PromptTemplate(
    template='Write a joke about the {topic}',
    input_variables=['topic']
)

jokeExplainPrompt = PromptTemplate(
    template='Explain the following joke -> {text}',
    input_variables=['text']
)

parser = StrOutputParser()

# passthrough = RunnablePassthrough()

# result = passthrough.invoke({'input':'black hole'})

chain = RunnableSequence(jokeprompt, model, parser, 
                         RunnableParallel({
                             'joke': RunnablePassthrough(),
                             'joke_explaination': RunnableSequence(jokeExplainPrompt, model, parser)   
                         }))

result = chain.invoke({'topic':'black hole'})

print(result)