from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal
from pydantic import BaseModel, Field
load_dotenv()
 
model = ChatGoogleGenerativeAI(model='gemini-3-flash-preview')

#schema
class Review(BaseModel):
    #Below is the validation on fields
    key_themes: list[str] = Field(description= 'Wrtie down all the key themes discussed in the review') 
    summary: str = Field(description='Provide brief summary')
    sentiment: Literal['pos', 'cons'] = Field(description='Return sentiment of the review either postive, negative and neutral')
    pros: Optional[list[str]] = Field(default=None, description='write down all the pros inside a list')
    cons: Optional[list[str]] = Field(default=None, description='write down all the cons inside a list')
    name: Optional[str] = Field(default=None, description='Write the name of the writer')    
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
print(result.name)