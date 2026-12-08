import glob
from langchain_classic.text_splitter import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

text = '''
    I felt surprisingly calm as I hopped onto the bus to Croydon. I was sure that I
had made the right decision, that Abdullah would be fine – that Ali would
look after him.
He was a sweetie. Really, he was. Not many brothers could have – or
would have – done what he did, getting onto Abdullah’s level, drawing him
out in that way. It was as if he really cared. And, if he had been faking it,
Abdullah would have sussed him out straight away. Kids like him are
amazingly intuitive. They just know when someone is genuine. They can
smell fakeness a mile away. But Abdullah hadn’t turned away from Ali and
clung to me; he had responded to his invitation and followed him, leaving me
standing there, looking after him anxiously, my heart in my mouth.
Abdullah had trusted him. I felt sure that I could, too.
Time to focus on me now, I thought, as I made my way to Croydon
Library for an art class.
I had always enjoyed drawing and art lessons but I really caught the bug
at my new school in my GCSE year. Between school trips to the National
Gallery and lessons with Ms Fergus, my art teacher, I learned to appreciate
art in its many forms and it turned out that I had a way with paints, pastels
and charcoal. I tell you, when I stepped into that art room, it was love at first
sight. And it only became stronger when I started to go out and look at other
artists’ work. Yup, this hijabi, inner city Muslim girl was in her element
among the ballet dancers of Degas, the landscapes of Monet and the abstracts
of Kandinsky.
What stops me from turning my back on it is the thought of my art teacher,
Ms Fergus, and how she had behaved when she saw my final piece of
coursework.
'''

loader = PyPDFLoader('../LangChain Document Loaders/books/she-wore-red-trainers.pdf')
doc = loader.load()


splitter = CharacterTextSplitter(
    chunk_size = 100,
    chunk_overlap = 0,
    separator=''
)

# for text
# text_split = splitter.split_text(doc[10].page_content)
# print(text_split)

# we can also split on document level
doc_split = splitter.split_documents(doc)
# print(doc_split)
print(doc_split[214].page_content)




# import glob
# from langchain_community.document_loaders import PyPDFLoader

# # 1. Use glob to find the actual path of the file
# # recursive=True is what makes the '**' work
# files = glob.glob("../**/she-wore-red-trainers.pdf", recursive=True)

# # 2. Check if the file was actually found
# if files:
#     # Use the first match found
#     actual_path = files[0]
#     print(f"File found at: {actual_path}")
    
#     # 3. Pass the real path to the loader
#     loader = PyPDFLoader(actual_path)
#     pages = loader.load()
#     print(f"Successfully loaded {len(pages)} pages.")
# else:
#     print("Error: Could not find 'she-wore-red-trainers.pdf' in any subdirectories.")