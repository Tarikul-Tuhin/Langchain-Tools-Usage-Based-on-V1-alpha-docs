from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load example document
with open("short story of Muhammad sallallahu alaihi wasallam.txt") as f:
    state_of_the_union = f.read()

text_splitter = RecursiveCharacterTextSplitter(
    # Set a really small chunk size, just to show.
    chunk_size=100,
    chunk_overlap=20,
    length_function=len,
    is_separator_regex=False,
)
texts = text_splitter.create_documents([state_of_the_union])
# print(texts)
# print(texts[0])
# print(texts[1])

text2 = text_splitter.split_text(state_of_the_union)

print(text2)
# --------------------------------- output -----------------------------------
# ['Introduction',
#  'Trying to summarize the life and legacy of Prophet Muhammad (peace be upon him) in this short guide', 
#  'in this short guide will not do him justice. We hope to dedicate a future guide entirely to him.', 
#  'However, we will try give you a short peek into his life by focusing on the major phases throughout',
#  'phases throughout his biography. This will include the phase of his life before he became a',
#  'before he became a Prophet, the 13 years he spent in Makkah, the 10 years he spent in Madinah, and',
#  'in Madinah, and the end of his life.'
# , .....]


from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.tools import tool
# from pydantic import BaseModel, Field


load_dotenv()

# Initialize LLM
api_key = os.getenv('GOOGLE_API_KEY')

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=api_key)

system_prompt = """You are a helpful assistant that helps people find information.
You are given a set of documents in lits. You must summarize the content of the documents in a concise manner.
You must answer in the language of the question. Make the summary concise and to the point. make sure to cover all the important points. Make bullet points if necessary."""

result = llm.invoke([
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": f"Summarize the following documents: {text2}"}
])

print('result', repr(result))
# --------------------------------- output -----------------------------------
#  AIMessage(content='This document summarizes the life of Prophet Muhammad (peace be upon him), 
# focusing on major phases:\n\n*   
# **Life Before Prophethood:** Born in Makkah around 570, orphaned early, 
# raised by his uncle Abu Talib. Known for his trustworthiness (al-Ameen), 
# he worked for Khadija, a merchant, and later married her at 25.\n*   
# **Being Chosen as a Prophet:** Received his first revelation in 610 in the cave of Hira, with the angel Jibreel commanding him to read. Khadija was the first to accept Islam.\n*
#    **Time in Makkah:** For 13 years, he secretly called people to Islam, facing persecution. Some Muslims migrated to Abyssinia for safety. 
# The death of his uncle and wife Khadija in 619 marked the "Year of Sorrow."\n* 
#   **Migrating to Madinah (Hijrah):** In response to increased persecution and a plot to kill him, Muhammad (peace be upon him) and his followers migrated to Madinah.\n* 
#   **Time in Madinah:** Built the first mosque, established brotherhood between migrants (Muhajiroon) and residents (Ansar).
#  Faced battles with enemies, including the Conquest of Makkah, where he showed forgiveness.\n*  
#  **Farewell Pilgrimage and Final Sermon:** In the 10th year after Hijrah, he performed Hajj and delivered his final sermon, emphasizing the sanctity of life and property, equality, and adherence to the Quran and Sunnah.\n* 
#   He passed away at the age of 63.',