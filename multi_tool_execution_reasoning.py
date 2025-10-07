
from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from pydantic import BaseModel, Field


load_dotenv()

# Initialize LLM
api_key = os.getenv('GOOGLE_API_KEY')

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=api_key)

@tool
def get_exchange_rate(from_currency: str, to_currency: str) -> float:
    """Fetch the exchange rate from one currency to another. 
    Always use this tool first when you need to convert between currencies."""
    rates = {
        ("USD", "EUR"): 0.85,
        ("EUR", "USD"): 1.18,
        ("USD", "JPY"): 110.0,
        ("JPY", "USD"): 0.0091,
    }
    return rates.get((from_currency, to_currency), -1.0)


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str, rate: float) -> str:
    """Convert an amount from one currency to another. 
    Must be used after obtaining the rate using get_exchange_rate."""
    converted = amount * rate
    return f"{amount} {from_currency} = {converted:.2f} {to_currency}"



model_with_tools = llm.bind_tools([get_exchange_rate, convert_currency])

messages = [
    {"role": "system", "content": (
        "You are a currency conversion assistant. "
        "To convert currencies, first use `get_exchange_rate` to get the rate, "
        "then call `convert_currency` with the rate and amount. "
        "Always follow this reasoning chain."
    )},
    {"role": "user", "content": "Convert 100 USD to EUR."}
]

ai_msg = model_with_tools.invoke(messages)
messages.append(ai_msg)

while hasattr(ai_msg, "tool_calls") and ai_msg.tool_calls:
    for tool_call in ai_msg.tool_calls:
        if tool_call["name"] == "get_exchange_rate":
            result = get_exchange_rate.invoke(tool_call)
        elif tool_call["name"] == "convert_currency":
            result = convert_currency.invoke(tool_call)
        messages.append(result)
    ai_msg = model_with_tools.invoke(messages)
    messages.append(ai_msg)

print('final response', repr(ai_msg))
## ---------------- output -------------------
# final response AIMessage(content='100 USD is 85.00 EUR.', 
# additional_kwargs={}, response_metadata={'prompt_feedback': {'block_reason': 0, 'safety_ratings': []}, 
# 'finish_reason': 'STOP', 'model_name': 'gemini-2.0-flash', 'safety_ratings': []}, 
# id='run--35089c96-61e4-4250-af76-8054b5edc949-0', 
# usage_metadata={'input_tokens': 200, 'output_tokens': 14, 'total_tokens': 214, 'input_token_details': {'cache_read': 0}})