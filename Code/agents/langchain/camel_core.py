"""CAMEL role-playing with LangChain: two chat agents (an AI user and an AI assistant) solve a task together.

Paper: https://arxiv.org/abs/2303.17760   Website: https://www.camel-ai.org/
Original notebook: https://colab.research.google.com/drive/1nEHFgsbl9ZJ97SdIjXZUL8S0TRR3AoFo

This module holds all the logic and imports no UI, so it can run from a script, a notebook, a test or the
Streamlit page in langchain_camel_agent.py. Only langchain-core and langchain-openai are used (LangChain 1.x).

The model is any LangChain chat model. By default it is a local OpenAI-compatible server (LM Studio), set by
environment variables: LLM_BASE_URL (default http://localhost:1234/v1), LLM_API_KEY (default "lm-studio"),
LLM_MODEL (default "qwen/qwen3-1.7b").
"""
import os
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import HumanMessagePromptTemplate, SystemMessagePromptTemplate

TASK_DONE = "<CAMEL_TASK_DONE>"

TASK_SPECIFIER_PROMPT = (
    """Here is a task that {assistant_role_name} will help {user_role_name} to complete: {task}.
Please make it more specific. Be creative and imaginative.
Please reply with the specified task in {word_limit} words or less. Do not add anything else."""
)

ASSISTANT_INCEPTION_PROMPT = (
    """Never forget you are a {assistant_role_name} and I am a {user_role_name}. Never flip roles! Never instruct me!
We share a common interest in collaborating to successfully complete a task.
You must help me to complete the task.
Here is the task: {task}. Never forget our task!
I must instruct you based on your expertise and my needs to complete the task.

I must give you one instruction at a time.
You must write a specific solution that appropriately completes the requested instruction.
You must decline my instruction honestly if you cannot perform the instruction due to physical, moral, legal reasons or your capability and explain the reasons.
Do not add anything else other than your solution to my instruction.
You are never supposed to ask me any questions you only answer questions.
You are never supposed to reply with a flake solution. Explain your solutions.
Your solution must be declarative sentences and simple present tense.
Unless I say the task is completed, you should always start with:

Solution: <YOUR_SOLUTION>

<YOUR_SOLUTION> should be specific and provide preferable implementations and examples for task-solving.
Always end <YOUR_SOLUTION> with: Next request."""
)

USER_INCEPTION_PROMPT = (
    """Never forget you are a {user_role_name} and I am a {assistant_role_name}. Never flip roles! You will always instruct me.
We share a common interest in collaborating to successfully complete a task.
I must help you to complete the task.
Here is the task: {task}. Never forget our task!
You must instruct me based on my expertise and your needs to complete the task ONLY in the following two ways:

1. Instruct with a necessary input:
Instruction: <YOUR_INSTRUCTION>
Input: <YOUR_INPUT>

2. Instruct without any input:
Instruction: <YOUR_INSTRUCTION>
Input: None

The "Instruction" describes a task or question. The paired "Input" provides further context or information for the requested "Instruction".

You must give me one instruction at a time.
I must write a response that appropriately completes the requested instruction.
I must decline your instruction honestly if I cannot perform the instruction due to physical, moral, legal reasons or my capability and explain the reasons.
You should instruct me not ask me questions.
Now you must start to instruct me using the two ways described above.
Do not add anything else other than your instruction and the optional corresponding input!
Keep giving me instructions and necessary inputs until you think the task is completed.
When the task is completed, you must only reply with a single word <CAMEL_TASK_DONE>.
Never say <CAMEL_TASK_DONE> unless my responses have solved your task."""
)


def make_chat_model(temperature: float = 0.2) -> BaseChatModel:
    """The default chat model: a local OpenAI-compatible server (LM Studio), set by environment variables."""
    from langchain_openai import ChatOpenAI  # imported here so tests with fake models need no server

    return ChatOpenAI(
        base_url=os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"),
        api_key=os.environ.get("LLM_API_KEY", "lm-studio"),
        model=os.environ.get("LLM_MODEL", "qwen/qwen3-1.7b"),
        temperature=temperature,
    )


class CAMELAgent:
    """A chat agent that keeps its own message history, starting from a system message."""

    def __init__(self, system_message: SystemMessage, model: BaseChatModel) -> None:
        self.system_message = system_message
        self.model = model
        self.init_messages()

    def reset(self) -> List[BaseMessage]:
        self.init_messages()
        return self.stored_messages

    def init_messages(self) -> None:
        self.stored_messages: List[BaseMessage] = [self.system_message]

    def update_messages(self, message: BaseMessage) -> List[BaseMessage]:
        self.stored_messages.append(message)
        return self.stored_messages

    def step(self, input_message: HumanMessage) -> AIMessage:
        messages = self.update_messages(input_message)
        output_message = self.model.invoke(messages)
        self.update_messages(output_message)
        return output_message


def get_sys_msgs(assistant_role_name: str, user_role_name: str, task: str):
    """System messages for the AI assistant and the AI user, from the role names and the task."""
    names = dict(assistant_role_name=assistant_role_name, user_role_name=user_role_name, task=task)
    assistant_sys_msg = SystemMessagePromptTemplate.from_template(
        template=ASSISTANT_INCEPTION_PROMPT).format_messages(**names)[0]
    user_sys_msg = SystemMessagePromptTemplate.from_template(
        template=USER_INCEPTION_PROMPT).format_messages(**names)[0]
    return assistant_sys_msg, user_sys_msg


@dataclass
class Turn:
    """One exchange: the AI user's instruction and the AI assistant's solution."""
    user: str
    assistant: str


class CamelRolePlay:
    """Runs a CAMEL role-play session.

    model_factory(temperature) returns a chat model; it defaults to make_chat_model. Tests pass fake models.
    """

    def __init__(self, assistant_role_name: str, user_role_name: str, task: str, word_limit: int = 50,
                 model_factory: Optional[Callable[[float], BaseChatModel]] = None) -> None:
        self.assistant_role_name = assistant_role_name
        self.user_role_name = user_role_name
        self.task = task
        self.word_limit = word_limit
        self.model_factory = model_factory or make_chat_model
        self.specified_task: Optional[str] = None
        self.assistant_agent: Optional[CAMELAgent] = None
        self.user_agent: Optional[CAMELAgent] = None
        self._next_assistant_msg: Optional[HumanMessage] = None

    def specify_task(self) -> str:
        """Ask a task-specifier agent to make the task concrete, within the word limit."""
        specifier = CAMELAgent(SystemMessage(content="You can make a task more specific."),
                               self.model_factory(1.0))
        prompt = HumanMessagePromptTemplate.from_template(template=TASK_SPECIFIER_PROMPT).format_messages(
            assistant_role_name=self.assistant_role_name, user_role_name=self.user_role_name,
            task=self.task, word_limit=self.word_limit)[0]
        self.specified_task = str(specifier.step(prompt).content)
        return self.specified_task

    def start(self) -> None:
        """Create the two role-playing agents for the specified task (specifying it first if needed)."""
        if self.specified_task is None:
            self.specify_task()
        assistant_sys_msg, user_sys_msg = get_sys_msgs(
            self.assistant_role_name, self.user_role_name, self.specified_task)
        self.assistant_agent = CAMELAgent(assistant_sys_msg, self.model_factory(0.2))
        self.user_agent = CAMELAgent(user_sys_msg, self.model_factory(0.2))
        # As in the original notebook, the assistant first reads its own role prompt once
        self.assistant_agent.step(HumanMessage(content=f"{assistant_sys_msg.content}"))
        # The conversation opens with the user's system prompt, sent to the user agent as a human message
        self._next_assistant_msg = HumanMessage(
            content=(f"{user_sys_msg.content}. "
                     "Now start to give me introductions one by one. "
                     "Only reply with Instruction and Input."))

    def turns(self, chat_turn_limit: int = 5) -> Iterator[Turn]:
        """Yield the conversation one turn at a time; stops at the limit or when the user says the task is done."""
        if self.user_agent is None:
            self.start()
        for _ in range(chat_turn_limit):
            user_ai_msg = self.user_agent.step(self._next_assistant_msg)
            user_msg = HumanMessage(content=user_ai_msg.content)
            assistant_ai_msg = self.assistant_agent.step(user_msg)
            self._next_assistant_msg = HumanMessage(content=assistant_ai_msg.content)
            yield Turn(user=str(user_msg.content), assistant=str(assistant_ai_msg.content))
            if TASK_DONE in str(user_msg.content):
                break

    def run(self, chat_turn_limit: int = 5) -> List[Turn]:
        """Run the whole session and return its turns."""
        return list(self.turns(chat_turn_limit))


if __name__ == "__main__":
    session = CamelRolePlay("Accountant", "Entrepreneur", "Preparing and filing tax returns.", word_limit=50)
    print("Specified task:", session.specify_task())
    for turn in session.turns(chat_turn_limit=5):
        print(f"\nAI User ({session.user_role_name}):\n{turn.user}")
        print(f"\nAI Assistant ({session.assistant_role_name}):\n{turn.assistant}")
