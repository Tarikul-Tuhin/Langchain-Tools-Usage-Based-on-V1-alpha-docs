# Tool execution loop example

from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool

load_dotenv()

# Initialize LLM
api_key = os.getenv('GOOGLE_API_KEY')

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=api_key)


@tool
def get_weather(location: str) -> str:
    """Get the weather at a location."""
    return f"It's sunny in {location}."

model_with_tools = llm.bind_tools([get_weather])

messages = [{"role": "user", "content": "What's the weather in Boston?"}]
# Ai will break the prompt and make it ready for the tool calls so we don't have to do it manually. 
# Ai will will generate the arguments for the tool calls from user prompts.
ai_message = model_with_tools.invoke(messages)

print(ai_message, 'ai message') 
# ---------------- output -------------------
# content='' additional_kwargs={'function_call': {'name': 'get_weather', 'arguments': '{"location": "Boston"}'}} 
# response_metadata={'prompt_feedback': {'block_reason': 0, 'safety_ratings': []}, 
# 'finish_reason': 'STOP', 'model_name': 'gemini-2.0-flash', 'safety_ratings': []} id='run--358861f7-0e85-4bca-a34e-b595206b8573-0'
# tool_calls=[{'name': 'get_weather', 'args': {'location': 'Boston'}, 'id': 'e8ffe1f5-fa00-4cee-8697-d1b4e3e41bd6', 'type': 'tool_call'}] 
# usage_metadata={'input_tokens': 22, 'output_tokens': 5, 'total_tokens': 27, 'input_token_details': {'cache_read': 0}}

# The blow line will append the ai message to the messages list so that 
# the next time we call the model it has the full context of the conversation including the tool calls.
messages.append(ai_message)
print('messages contain ai_msg', messages)
# ---------------- output -------------------
# [{'role': 'user', 'content': "What's the weather in Boston?"}, 
# AIMessage(content='', additional_kwargs={'function_call': {'name': 'get_weather', 'arguments': '{"location": "Boston"}'}}, 
# response_metadata={'prompt_feedback': {'block_reason': 0, 'safety_ratings': []}, 
# 'finish_reason': 'STOP', 'model_name': 'gemini-2.0-flash', 'safety_ratings': []}, 
# id='run--33a713f7-f422-4f89-9776-84abae4be8c6-0', 
# tool_calls=[{'name': 'get_weather', 'args': {'location': 'Boston'}, 'id': 'be80ba38-b005-47e7-88dc-ef431ceca44b', 'type': 'tool_call'}], 
# usage_metadata={'input_tokens': 22, 'output_tokens': 5, 'total_tokens': 27, 'input_token_details': {'cache_read': 0}})]


# Now our tools will give us the results for the tool calls that the ai made.
# Step 2: Execute tools and collect results
for tool_call in ai_message.tool_calls:
    # Execute the tool with the generated arguments
    tool_result = get_weather.invoke(tool_call)
    # Append the tool result to the messages
    messages.append(tool_result)

# Now ai will again be called with the full context of the conversation including the tool results.
# Step 3: Pass results back to model for final response
final_response = model_with_tools.invoke(messages)
print(final_response.text)
# ---------------- output -------------------
# <bound method BaseMessage.text of AIMessage(content="It's sunny in Boston.", additional_kwargs={}, response_metadata={'prompt_feedback': {'block_reason': 0, 'safety_ratings': []}, 
# 'finish_reason': 'STOP', 'model_name': 'gemini-2.0-flash', 'safety_ratings': []}, 
# id='run--4b1cc0dd-4c07-4310-9913-05a06706d3bc-0', 
# usage_metadata={'input_tokens': 38, 'output_tokens': 8, 'total_tokens': 46, 'input_token_details': {'cache_read': 0}})>