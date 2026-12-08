from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

chatmodel = ChatOpenAI(model='gpt-4', temperature=1.5, max_completion_tokens=5)
result = chatmodel.invoke("Who is greatest of all time, i need 5 names. No explanation")
print(result.content)