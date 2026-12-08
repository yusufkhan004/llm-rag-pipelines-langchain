from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

model = ChatAnthropic("Claud-3-5-sonnet-20241022")
result = model.invoke('What is the capital of tokyo')

print(result.content)