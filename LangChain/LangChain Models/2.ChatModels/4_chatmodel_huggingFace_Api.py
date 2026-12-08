from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.2-1B-Instruct",
    task="text-generation",
    max_new_tokens=512,
    temperature=0.7
)

# 3. Initialize the Chat Model
model = ChatHuggingFace(llm=llm)

# 4. Invoke
print("Sending request to TinyLlama...")
try:
    # You can invoke the model directly with a string or a list of messages
    result = model.invoke("Hi!! who are you?")
    print("-" * 30)
    print(result.content)
except Exception as e:
    print(f"An error occurred: {e}")