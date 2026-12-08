from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv

load_dotenv()

model1 = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

model2 = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

notesPrompt = PromptTemplate(
    template='Generate short notes on the following text \n {topic}',
    input_variables=['topic']
)

quizPrompt = PromptTemplate(
    template='Generate 2 to 3 Quiz on the following text \n {topic}',
    input_variables=['topic']
)

mergePrompt = PromptTemplate(
    template='Merge the provided notes and quiz into a single document \n notes -> {notes} and quiz -> {quiz}',
    input_variables=['notes', 'quiz']   
)
parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes':  notesPrompt | model1 | parser,
    'quiz' : quizPrompt | model2 | parser
})

merge_chain = mergePrompt | model1 | parser

chain = parallel_chain | merge_chain

text = '''
    Black Holes
Black holes are among the most mysterious cosmic objects, much studied but not fully understood. These objects aren’t really holes. They’re huge concentrations of matter packed into very tiny spaces. A black hole is so dense that gravity just beneath its surface, the event horizon, is strong enough that nothing – not even light – can escape. The event horizon isn’t a surface like Earth’s or even the Sun’s. It’s a boundary that contains all the matter that makes up the black hole.
There is much we don’t know about black holes, like what matter looks like inside their event horizons. However, there is a lot that scientists do know about black holes.
'''

result = chain.invoke({'topic': text})
print(result)

chain.get_graph().draw_ascii()