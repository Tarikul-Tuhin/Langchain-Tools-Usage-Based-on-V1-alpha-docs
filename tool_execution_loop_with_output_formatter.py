# Tool execution loop example

from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from pydantic import BaseModel, Field


load_dotenv()

# Initialize LLM
api_key = os.getenv('GOOGLE_API_KEY')

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=api_key)


class Customer(BaseModel):
    """A customer with details."""
    id: str = Field(..., description="The id of the customer")
    age: int = Field(..., description="The age the customer")
    name: str = Field(..., description="The name of the customer")

@tool
def get_customer_info(id: str) -> Customer:
    """Get customer info by id. if id is 1 return Customer(BaseModel) model, if id is 2 return Customer(BaseModel) model else return not found. if id is not in number try to parse it to number."""
    if id == "1":
        return Customer(id="1", name="Customer's name is Tuhin.", age=30)
    elif id == "2":
        return Customer(id="2", name="Customer's name is Tarikul.", age=25)
    else: 
        return "Customer not found"

model_with_tools = llm.bind_tools([get_customer_info])



messages = [{"role": "user", "content": "Get customer info for id two"}]
ai_msg = model_with_tools.invoke(messages)
# print('result of tool', ai_msg)

messages.append(ai_msg)

for tool_call in ai_msg.tool_calls:
    tool_result = get_customer_info.invoke(tool_call)
    messages.append(tool_result)


model_with_structure_output = model_with_tools.with_structured_output(Customer)
final_response = model_with_structure_output.invoke(messages)

customer = Customer.model_validate(final_response)

print('customer', customer.age, customer.name, customer.id)

print('final response', repr(final_response))