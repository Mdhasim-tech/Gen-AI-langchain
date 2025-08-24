from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory  # ✅ updated import
from langchain_core.chat_history import BaseChatMessageHistory
from dotenv import load_dotenv

# Load environment variables (for Google API key)
load_dotenv()

# ✅ 1. Create your Google Generative AI chat model
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# ✅ 2. Define the prompt with memory placeholder
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),  # keeps conversation history
    ("human", "{input}")
])

# ✅ 3. Bind model with prompt
runnable = prompt | llm

# ✅ 4. Store conversation history (per-session, in-memory dict)
store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()  # ✅ now correct
    return store[session_id]

# ✅ 5. Add memory handling with RunnableWithMessageHistory
runnable_with_history = RunnableWithMessageHistory(
    runnable,
    get_session_history,
    input_messages_key="input",      # maps {input} to human message
    history_messages_key="history",  # maps history placeholder
)

# ✅ 6. Use it in a conversation
config = {"configurable": {"session_id": "user123"}}

print("=== Chat Started ===")
response1 = runnable_with_history.invoke(
    {"input": "Hello, who are you?"},
    config=config
)
print("AI:", response1.content)

response2 = runnable_with_history.invoke(
    {"input": "Can you remind me what I just asked?"},
    config=config
)
print("AI:", response2.content)
