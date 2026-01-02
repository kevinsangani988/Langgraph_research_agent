from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import SystemMessage,AIMessage,HumanMessage, BaseMessage
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
import asyncio
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages
from langchain_core.prompts import ChatPromptTemplate
import operator

load_dotenv()

model = ChatOpenAI(model="gpt-4.1")
optimizer_model = ChatOpenAI(model='gpt-5')

# client = MultiServerMCPClient(
#     {
#         "basic-server" : {
#         "transport" : "stdio",
#         "command" : "python",
#         "args" : ["D:\personal_assistant\learn\server2.py"]
#     }
# }
# )

class Question_devide(BaseModel):
    sub1 : str = Field(description="this is first subtask to perform a research on our task")
    sub2 : str = Field(description="this is second subtask to perform a research on our task")
    sub3 : str = Field(description="this is third subtask to perform a research on our task")
    sub4 : str = Field(description="this is fourth subtask to perform a research on our task")
    sub5 : str = Field(description="this is fifth subtask to perform a research on our task")

class Evaluation(BaseModel):
    score : int = Field(description="it gives score based on clarity , information quality out of 10", ge=0, le=10)
    feedback : str = Field(description="it will provide feedback on areas where our prediction can improve")


model_subtask = model.with_structured_output(Question_devide)
model_evaluation = model.with_structured_output(Evaluation)

def merge_dicts(left: dict, right: dict) -> dict:
    """Merge two dictionaries"""
    return {**left, **right}

async def main():
    # tools = await client.get_tools()
    # model_with_tools = model.bind_tools(tools)

    class SubtaskState(TypedDict):
        messages: Annotated[list[BaseMessage], add_messages]
        subtask: dict  # Changed from dict['str': 'str'] to just dict
        results: Annotated[dict, merge_dicts]  # Add the merge reducer here
        final_response: str
        score : int
        feedback : str

        feedback_history: Annotated[list[str], operator.add]
        response_history: Annotated[list[str], operator.add]

    subtask_graph = StateGraph(SubtaskState)

    async def classification(state: SubtaskState):
        question = state['messages'][-1].content
        if len(question)<50:
            return 'simple'
        else:
            return 'complex'

    async def devide_subtasks(state : SubtaskState):
        messages= state['messages'][-1].content
        prompt = f"you are helpful assistant and your task is to devide given question into 5 subtasks which will help us to go and research about it in a INDEPENDENT manner and no toppic is correlate to each other those five topics are : \n sub1 : Primary Drivers / Mechanisms, \n sub2 : Background & Context \n sub3 : Data, Evidence & Case Studies \n sub4 : Comparisons & Alternatives \n  sub5 : Risks, Limitations & Future Outlook\n the question you have to perform operation on is : {messages}.  WARNING : please give answer in my defined structured output"
        response = await model_subtask.ainvoke(prompt)
        return {"subtask" : {"sub1" : response.sub1, "sub2": response.sub2, "sub3": response.sub3, "sub4": response.sub4, "sub5":response.sub5}, "results": {}}

    # tool_node = ToolNode(tools)
    async def simple_task(state: SubtaskState):

        messages = state['messages'][-1].content
        prompt = f"you are helpful assistant! can you give answer of this question in polite way : {messages}"
        response = await model.ainvoke(prompt)
        return {'final_response': response.content}

    async def research_operation(state: SubtaskState, key: str):
        instruction = state['subtask'][key]
        messages = state["messages"][-1].content
        prompt = f"You are an expert research assistant. Each task must focus ONLY on its assigned dimension and must be written concisely, factually. topic you have to research about is {instruction} and the user asked to research in this domain {messages}"
        response = await model.ainvoke(prompt)
        updated_results = {**state["results"], **{key: response.content}}
        return {"results": updated_results}
    
    subtask_graph.add_node("classify", classification)
    subtask_graph.add_node("simple_task", simple_task)
    subtask_graph.add_node("subtasking", devide_subtasks )
    
    
    def make_res(tag):
        async def fn(s):
            return await research_operation(s, tag)
        return fn

    subtask_graph.add_node("res1", make_res("sub1"))
    subtask_graph.add_node("res2", make_res("sub2"))
    subtask_graph.add_node("res3", make_res("sub3"))
    subtask_graph.add_node("res4", make_res("sub4"))
    subtask_graph.add_node("res5", make_res("sub5"))

    async def overall(state: SubtaskState):
        return {}

    async def join_research(state : SubtaskState):
        messages= state["messages"][-1].content
        ov1 = state['results']['sub1']
        ov2 = state['results']['sub2']
        ov3 = state['results']['sub3']
        ov4 = state['results']['sub4']
        ov5 = state['results']['sub5']
        prompt = f' you are good writer so write an overall research on {messages} based on our research {ov1} , {ov2}, {ov3}, {ov4}, {ov5} '
        final_response = await model.ainvoke(prompt)
        return {'final_response' : final_response.content}
    
    async def feedback(state : SubtaskState):
        question = [m for m in state['messages'] if isinstance(m, HumanMessage)]
        final_response = state["final_response"]
        prompt = f"you are good evauator of the NLP system evaluating on clarity language , structure of flow parameters. you have to rate this final output of 10. also give feedback on areas we can improve and here i am providing you the {question} and response of it was {final_response}"
        response = await model_evaluation.ainvoke(prompt)
        return {'score': response.score, 'feedback': response.feedback, 'feedback_history' : [response.feedback]}
    
    async def router_evaluate(state : SubtaskState):
        if state['score'] >=7:
            return "approved" 
        else: 
            return "not_approved"
        
    async def optimizer(state : SubtaskState):
        question = [m for m in state['messages'] if isinstance(m, HumanMessage)]

        prompt = f'''as a good optimizer of NLP tasks you have to improve quality of clarity , structure of flow, understanding 
        question was {question}
previously generated output is : {state["final_response"]} 
and we have to improve on these following criteria {state["feedback"]}
'''
        response = await optimizer_model.ainvoke(prompt)
        return {'final_response' : response.content, 'response_history' : [response.content]}
        
    subtask_graph.add_node("overall", overall)
    subtask_graph.add_node("join", join_research)
    subtask_graph.add_node("score", feedback)
    subtask_graph.add_node("optimizer", optimizer)

    # subtask_graph.add_node("tools", tool_node)


    subtask_graph.add_conditional_edges(START, classification, {'simple': 'simple_task', 'complex': 'subtasking' })

    subtask_graph.add_edge('simple_task', 'score')
    subtask_graph.add_conditional_edges('score', router_evaluate, {'approved': END, 'not_approved' : 'optimizer'})

    subtask_graph.add_edge("subtasking", "res1")
    subtask_graph.add_edge("subtasking", "res2")
    subtask_graph.add_edge("subtasking", "res3")
    subtask_graph.add_edge("subtasking", "res4")
    subtask_graph.add_edge("subtasking", "res5")

    subtask_graph.add_edge("res1", "overall")
    subtask_graph.add_edge("res2", "overall")
    subtask_graph.add_edge("res3", "overall")
    subtask_graph.add_edge("res4", "overall")
    subtask_graph.add_edge("res5", "overall")

    subtask_graph.add_edge("overall", "join")
    subtask_graph.add_edge("join", "score")
    subtask_graph.add_conditional_edges("score", router_evaluate,{'approved': END, 'not_approved' : 'optimizer'})
    
    subtask_graph.add_edge('optimizer', 'score')
    # subtask_graph.add_conditional_edges("messages", tools_condition)
    # subtask_graph.add_edge("tools", "messages")

    workflow = subtask_graph.compile()
    response  = await workflow.ainvoke({'messages' : [HumanMessage(content="how china grew his GDP so fast?")]})
    print(response)

if __name__ == '__main__' : 
    asyncio.run(main())