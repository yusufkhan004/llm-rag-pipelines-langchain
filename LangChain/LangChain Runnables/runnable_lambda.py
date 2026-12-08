from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

jokeprompt = PromptTemplate(
    template='Write a joke about the {topic}',
    input_variables=['topic']
)

jokeExplainPrompt = PromptTemplate(
    template='Explain the following joke -> {text}',
    input_variables=['text']
)

parser = StrOutputParser()

def word_counter(text):
    return len(text.split())

# chain = RunnableSequence(jokeprompt, model, parser, RunnableLambda(word_counter))

chain = RunnableSequence(jokeprompt, model, parser, jokeExplainPrompt, model, parser,
                         RunnableParallel({
                             'joke': RunnablePassthrough(),
                            #  'no_of_words': RunnableLambda(word_counter)
                            'no_of_words': lambda x: len(x.split())
                         }))
result = chain.invoke({'topic': 'black hole'})
final_result = '''{} \n word count - {}'''.format(result['joke'], result['no_of_words'])
print(final_result)