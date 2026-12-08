from langchain import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id = 'meta-llama/Llama-3.2-1B-Instruct',
    task = 'text_generation',
    pipeline_kwargs = dict(
        temperature = 0.5,
        max_new_tokens = 100
    )
)
model = ChatHuggingFace(llm)

result = model.invoke('who are you??')
print(result.content)