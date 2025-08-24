# This is the second component of langchain - PromptTemplates
'''
 Hard-coding your questions to the LLM is not flexible.Prompt templates are a simple but powerful way to create resuable prompts with dynamic inputs
'''
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

# Loading the env variables
load_dotenv()


# Define the template string with a placeholder called {topic}
template_string="You are a helpful assistant.Tell me a short,interesting fact about {topic}"

# Create the ChatPromptTemplate object from the string
prompt_template=ChatPromptTemplate.from_template(template_string)

# Use the .format() method to fill in the input variable
formatted_prompt=prompt_template.format(topic="the planet Mars")

print(formatted_prompt)
print(type(formatted_prompt))

llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash")
response=llm.invoke(formatted_prompt)
print(response.content)