from langchain.messages import SystemMessage, AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()
model = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

messages = [
    SystemMessage(content='You are a muslim imam'),
    HumanMessage(content='Spread me allahs deen i.e. islam')
]

result = model.invoke(messages)
messages.append(result.text)

print(messages)