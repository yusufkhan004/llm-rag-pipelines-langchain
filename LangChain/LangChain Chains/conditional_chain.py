from typing import Literal

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()

model1 = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

parser = StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(description='Give the sentiment of the feeback')

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template='Classify the sentiment of the following feedback text into positive and negative \n {feedback} \n {format_instruction}',
    input_variables=['feedback'],
    partial_variables={'format_instruction': parser2.get_format_instructions()}
)

classifier_chain = prompt1 | model1 | parser2

# result = classifier_chain.invoke({'feedback':'This is the terrible smartphone'})

# print(result.sentiment)

# demoChain = RunnableBranch(
#     (condition1, chain1),
#     (condition2, chain2),
#     default chain
# )

prompt2 = PromptTemplate(
    template='Write an appropriate response for this positive feedback \n {feedback}',
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template='Write an appropriate response for this negative feedback \n {feedback}',
    input_variables=['feedback']
)

branchChain = RunnableBranch(
    (lambda x: x.sentiment == 'positive', prompt2 | model1 | parser),
    (lambda x: x.sentiment == 'negative', prompt3 | model1 | parser),
    RunnableLambda(lambda x: 'Could not find sentiments')
)

chain = classifier_chain | branchChain 

result = chain.invoke({'feedback':'This is the terrible smartphone'})

print(result)

chain.get_graph().print_ascii()