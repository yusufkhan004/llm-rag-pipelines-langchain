# We use to create the dynamic prompt template using ChatPromptTemplate

from langchain_core.prompts import ChatPromptTemplate
from langchain.messages import SystemMessage, HumanMessage

# This wont work as it is a issue in langchain itself, alternatively we have a solution for this 
# chat_template = ChatPromptTemplate(
#     [SystemMessage(content='You are a helpful {domain} experts'),
#      HumanMessage(content='Explain in simple terms, what is {topic}')]
# )

# This will work 
# chat_template = ChatPromptTemplate([
#     ('system', 'You are a helpful {domain} experts'),
#     ('human', 'Explain in simple terms, what is {topic}')
# ])

# This will also work 
chat_template = ChatPromptTemplate.from_messages([
    ('system', 'You are a helpful {domain} experts'),
    ('human', 'Explain in simple terms, what is {topic}')
])



prompt = chat_template.invoke({'domain': 'cricket', 'topic': 'football'}) 

print(prompt)