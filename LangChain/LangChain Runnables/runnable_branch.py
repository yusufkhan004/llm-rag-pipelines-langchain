from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda, RunnableBranch

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

report_prompt = PromptTemplate(
    template='Write a detailed report about the topic - {topic}',
    input_variables=['topic']
)

summarize_prompt = PromptTemplate(
    template='Write a summary of the following report - {text}',
    input_variables=['text']
)

parser = StrOutputParser()

# chain = RunnableSequence(report_prompt, model, parser, 
#                          RunnableBranch(
#                              (lambda x:len(x.split()) > 500, RunnableSequence(summarize_prompt, model, parser)),
#                              RunnablePassthrough()
#                          ))

# USING LCEL
chain = report_prompt | model |  parser |  RunnableBranch(
                             (lambda x:len(x.split()) > 500, RunnableSequence(summarize_prompt, model, parser)),
                             RunnablePassthrough())

result = chain.invoke({'topic':'black hole'})
print(result)