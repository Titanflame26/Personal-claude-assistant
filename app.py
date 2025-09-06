from flask import Flask, jsonify, request
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.chains import ConversationChain
from langchain.agents import Tool, AgentType, initialize_agent
from langchain.utilities import SerpAPIWrapper
from langchain.memory import ConversationBufferMemory
from langchain.prompts.chat import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
    AIMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
import os

load_dotenv()
GROQ_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_KEY:
    raise ValueError("Please set your GROQ_API_KEY in the environment")

app = Flask(__name__)

def get_llm():
    return ChatGroq(model="llama-3.1-8b-instant", api_key=GROQ_KEY)

@app.route('/')
def hello_world():
    return 'Hello, World!'

@app.route('/ask', methods=['POST'])
def ask_assistant():
    try:
        data = request.get_json(force=True)
        if not data or "message" not in data:
            return jsonify({"error": "No 'message' field provided"}), 400

        messages = data["message"]
        user_msgs = [m for m in messages if m.get('role') == 'user']
        if not user_msgs:
            return jsonify({"error": "No user message found"}), 400

        user_input = user_msgs[-1]['content']
        llm = get_llm()

        message_list = [
            SystemMessagePromptTemplate.from_template(
                "You are a friendly AI assistant that responds concisely with helpful details."
            ),
            MessagesPlaceholder(variable_name="history"),
            HumanMessagePromptTemplate.from_template("{input}")
        ]

        prompt = ChatPromptTemplate.from_messages(message_list)
        memory = ConversationBufferMemory(return_messages=True)
        conversation = ConversationChain(memory=memory, prompt=prompt, llm=llm)

        result = conversation.predict(input=user_input)
        return jsonify({"status": "success", "message": result})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/search', methods=['POST'])
def search_with_assistant():
    try:
        data = request.get_json(force=True)
        if not data or "message" not in data:
            return jsonify({"error": "No 'message' field provided"}), 400

        msgs = data["message"]
        user_msgs = [m for m in msgs if m.get('role') == 'user']
        if not user_msgs:
            return jsonify({"error": "No user message found"}), 400

        user_input = user_msgs[-1]['content']
        llm = get_llm()

        search = SerpAPIWrapper()
        tools = [
            Tool(
                name="Current Search",
                func=search.run,
                description="Helpful for questions about recent events or world information"
            ),
        ]

        memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
        agent_chain = initialize_agent(
            tools,
            llm,
            agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,
            memory=memory,
            agent_kwargs={
                "memory_prompts": [MessagesPlaceholder(variable_name="chat_history")],
                "input_variables": ["input", "agent_scratchpad", "chat_history"]
            }
        )

        result = agent_chain.run(input=user_input)
        return jsonify({"status": "success", "message": result})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
