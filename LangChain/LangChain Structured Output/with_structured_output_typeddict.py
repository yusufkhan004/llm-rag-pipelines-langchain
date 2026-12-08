from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

#schema
class Review(TypedDict):
    key_themes: Annotated[list[str], "Wrtie down all the key themes discussed in the review"]
    summary: Annotated[str, 'Provide brief summary'] #used annotated here for providing info to pass to llm to generate correctly
    sentiment: Annotated[str,' Return sentiment of the review either postive, negative and neutral']
    pros: Annotated[Optional[list[str]], 'write down all the pros inside a list']
    cons: Annotated[Literal["positive", "negative"], 'write down all the cons inside a list']
    
structured_model = model.with_structured_output(Review)

result = structured_model.invoke("""
    She Wore Red Trainers by Na'ima B. Robert is a contemporary Young Adult novel that explores themes of faith, grief, first love, and the complexities of staying true to one's values in a modern world.

Here is a summary of the story:

The Meeting
The story follows two main protagonists: Ali, a popular and athletic boy who is struggling with the recent loss of his mother, and Zinab, a determined, hijab-wearing girl who stands out because of her vibrant red trainers. They meet at a local park, and despite their different backgrounds, they feel an immediate, unspoken connection.

The Conflict
The narrative alternates between their perspectives as they navigate their growing feelings for each other:

Ali's Journey: He is trying to find his footing again after his mother's death. He feels a pull toward his faith but also faces the pressures of typical teenage life.

Zinab's Journey: She is focused on her art and her identity as a young Muslim woman. She is wary of "falling in love" in a way that compromises her principles or her family’s expectations.

The Resolution
The book distinguishes itself from typical YA romances by focusing on Halal courtship. Instead of a secret romance, Ali and Zinab choose to involve their families. They navigate the boundaries of their faith, proving that they can honor their traditions while pursuing a deep, romantic connection.

The "red trainers" serve as a symbol of Zinab’s individuality—showing that she can be a devout Muslim while still being modern, stylish, and uniquely herself.
""")

print(result)
print(result['summary'])
print(result['sentiment']) 