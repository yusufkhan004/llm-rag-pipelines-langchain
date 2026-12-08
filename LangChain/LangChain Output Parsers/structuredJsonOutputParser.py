from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_classic.output_parsers.structured import ResponseSchema, StructuredOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.2-1B-Instruct",
    task="text-generation",
    max_new_tokens=512,
    temperature=0.7
)

model = ChatHuggingFace(llm=llm)

schema = [
    ResponseSchema(name= 'fact1', description='Fact1 about the topic'),
    ResponseSchema(name= 'fact2', description='Fact2 about the topic'),
    ResponseSchema(name= 'fact3', description='Fact3 about the topic')
]

parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template = 'Give 3 facts about {topic} \n {format_instruction}',
    input_variables = ['topic'],
    partial_variables = {'format_instruction': parser.get_format_instructions()}
)

# prompt = template.invoke({'topic': 'The Black hole'})

# result = model.invoke(prompt)

# final_result = parser.parse(result.content)
chain = template | model | parser
result = chain.invoke({'topic': 'The Black hole'})
print(result)