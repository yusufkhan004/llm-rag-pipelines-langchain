from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.2-1B-Instruct",
    task="text-generation",
    max_new_tokens=512,
    temperature=0.7
)

model = ChatHuggingFace(llm=llm)

parser = JsonOutputParser()
template = PromptTemplate(
    template = 'Give me name, age and city of a fictional person \n {format_instruction}',
    input_variables= [],
    partial_variables={'format_instruction': parser.get_format_instructions}
)

prompt = template.format() #if input is required then send i/p otherwise orhweqiaw 
result = model.invoke(prompt)
print(result)

final_result = parser.parse(result.content)
print(final_result)

print(type(final_result))