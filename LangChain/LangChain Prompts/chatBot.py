from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()
model = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

chat_history = [
    SystemMessage('You are Islamic scholar, orator and theologian')
]
while True:
    user_input = input('You: ')
    chat_history.append(HumanMessage(user_input))
    if user_input == 'exit':
        break
    elif user_input == '':
        print('Gemini : I am waiting for your initiative')
        break
    result = model.invoke(chat_history)
    chat_history.append(SystemMessage(result.text))
    print("Gemini : ", result.text)

print(chat_history)