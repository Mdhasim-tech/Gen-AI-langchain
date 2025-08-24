# First component of langchain- Wrappers
# This is the wrapper we have been using for Gemnini
from langchain_google_genai import ChatGoogleGenerativeAI

# You initialize the specific model you want to use
llm=ChatGoogleGenerativeAI(model='gemini-2.5-flash')

# If you want to switch to OpenAI,you'd just change this part!
# from langchain_openai import ChatOpenAI
# llm=ChatOpenAI(model="gpt-4o")