'''
🔗 LangChain Chains (Module 2 – Part 3)
1. What are Chains?

A Chain is just a pipeline:
You pass input → through steps → get output.

Each step could be:

An LLM

A prompt template

A function

Or even another chain

👉 This makes workflows reusable and modular.

2. Simple Chain (LLMChain)

The most common chain is LLMChain:
It connects:

1) A PromptTemplate

2) An LLM Wrapper
'''

from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import LLMChain
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

# LLM
llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# Prompt template
# prompt=ChatPromptTemplate.from_template(
#     "Give me a motivational quote about {topic}."
# )

# The above prompt was a simple human message but chains allows us to define different roles
# prompt=ChatPromptTemplate.from_messages(
#     [
#         ("system","You are a helpful assistant."),
#         ("human","Tell me a fact about {topic}")
#     ]
# )


# # Chain = Prompt + LLM
# chain = prompt | llm

# # Run the chain
# response=chain.invoke({"topic":"perseverance"})
# print(response.content)


'''
⚡ Why Roles Matter

Better Control
If you dump everything as a string, the model just sees:
"You are a helpful assistant. Tell me a fact about Mars".
It might confuse the instruction with the user query.

Consistency in multi-turn conversations
Roles keep track of who said what.

Without roles → hard to manage chat history.

With roles → LangChain can maintain memory properly.

Aligns with API standards

OpenAI, Google Gemini, Anthropic → all rely on role-based chat formatting.

Roles = the universal protocol for LLM chats.

✅ Summary

System = defines behavior/policy of assistant

Human = user input/query

AI = model response
'''


'''
3. Sequential Chains

Sometimes you need multiple steps, e.g.:

Generate a blog outline

Expand it into a full article

Example (SimpleSequentialChain)

'''

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# Step 1: Outline generator
outline_prompt = ChatPromptTemplate.from_template(
    "Write an outline for a blog about {topic}."
)
outline_chain = outline_prompt | llm | StrOutputParser()  # ensure plain string output

# Step 2: Expand outline into blog
blog_prompt = ChatPromptTemplate.from_template(
    "Expand this outline into 50 lines paragraph:\n{outline}"
)
blog_chain = blog_prompt | llm | StrOutputParser()

# Combine: feed topic → outline → blog
overall_chain = (
    {"outline": outline_chain, "topic": RunnablePassthrough()}  # map outline to blog input
    | blog_chain
)

# To see only the outline_chain output
outline_result = outline_chain.invoke({"topic": "Artificial Intelligence"})
print("OUTLINE:\n", outline_result)

# Run
result = overall_chain.invoke({"topic": "Artificial Intelligence"})
print(result)

