from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

model1 = ChatOpenAI()

parser = StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal["Positive", "Negative"] = Field(description=" Give the sentiment of the feedback")

parser2 = PydanticOutputParser(pydantic_object=Feedback)

propmt1 = PromptTemplate(
    template="Classify the following feedback into Positive or Negative sentiment \n {feedback} \n{format_instruction} .",
    input_variables=["feedback"],
    partial_variables={"format_instruction": parser2.get_format_instructions()}
)


clasifier_chain = propmt1 | model1 | parser2

prompt2 = PromptTemplate(
    template="Write an appropriate response to this positive feedback \n {feedback}.",
    input_variables=["feedback"]
)

prompt3 = PromptTemplate(
    template="Write an appropriate response to this negative feedback \n {feedback}.",
    input_variables=["feedback"]
)

branch_chain = RunnableBranch(
    (
        lambda x: x.sentiment == "Positive",   # dot notation
        prompt2 | model1 | parser
    ),
    (
        lambda x: x.sentiment == "Negative",
        prompt3 | model1 | parser
    ),
    RunnableLambda(lambda x: "No sentiment detected")
)

chain = clasifier_chain | branch_chain

print(chain.invoke({"feedback": "I love the new design of your website! It's so user-friendly and visually appealing."}))

print(chain.invoke({"feedback": "I'm really disappointed with the customer service I received. My issue was not resolved and I felt ignored."}))

chain.get_graph().print_ascii()