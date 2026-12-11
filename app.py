import asyncio
import json
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai
from mcp import Client, StdioServerParameters


load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-3.8-flash"
SYSTEM_INSTRUCTION = (
    "You are a helpful chatbot. Answer the latest user message directly. "
    "If the latest message is a greeting, greet the user. "
    "Do not repeat the previous answer unless it answers the latest message. "
    "Use the add_numbers tool for arithmetic."
)

if not API_KEY:
    st.error("Gemini API key not found. Add GEMINI_API_KEY to your local .env file.")
    st.stop()

gemini = genai.Client(api_key=API_KEY)


async def get_bot_reply(user_text, previous_interaction_id):
    server_file = Path(__file__).with_name("server.py")
    server = StdioServerParameters(
        command=sys.executable,
        args=[str(server_file)],
    )

    trace = []

    async with Client(server) as mcp:
        mcp_tools = (await mcp.list_tools()).tools
        tool_names = ", ".join(tool.name for tool in mcp_tools) or "none"

        trace.append(
            f"The MCP client started server.py over stdio and discovered: {tool_names}."
        )

        gemini_tools = [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description or tool.name,
                "parameters": tool.input_schema,
            }
            for tool in mcp_tools
        ]

        trace.append("The app sent your message and the tool list to Gemini.")

        interaction = gemini.interactions.create(
            model=MODEL_NAME,
            input=user_text,
            tools=gemini_tools,
            system_instruction=SYSTEM_INSTRUCTION,
            previous_interaction_id=previous_interaction_id,
        )

        # Gemini may request an MCP tool. Run it, return its result to Gemini,
        # and repeat until Gemini has produced a regular chat reply.
        for _ in range(5):
            function_calls = [
                step for step in interaction.steps
                if step.type == "function_call"
            ]

            if not function_calls:
                break

            function_results = []

            for function_call in function_calls:
                name = function_call.name
                arguments = function_call.arguments

                trace.append(f"Gemini requested the MCP tool {name} with {arguments}.")

                result = await mcp.call_tool(name, arguments)

                result_text = "\n".join(
                    part.text
                    for part in result.content
                    if getattr(part, "text", None)
                )

                if not result_text:
                    result_text = json.dumps(
                        result.structured_content or {},
                        ensure_ascii=False,
                    )

                trace.append(f"server.py returned: {result_text}")

                function_results.append(
                    {
                        "type": "function_result",
                        "name": name,
                        "call_id": function_call.id,
                        "result": [
                            {"type": "text", "text": result_text}
                        ],
                    }
                )

            trace.append("The app sent the MCP tool result back to Gemini.")

            interaction = gemini.interactions.create(
                model=MODEL_NAME,
                input=function_results,
                tools=gemini_tools,
                system_instruction=SYSTEM_INSTRUCTION,
                previous_interaction_id=interaction.id,
            )
        else:
            raise RuntimeError("Gemini requested too many tool-call rounds.")

        if not any(step.type == "function_call" for step in interaction.steps):
            trace.append("Gemini finished the reply.")

        reply = interaction.output_text or "Gemini returned no text."
        return reply, trace, interaction.id


st.set_page_config(page_title="My MCP Learning Chatbot", page_icon="💬")
st.title("My MCP Learning Chatbot")
st.caption("Gemini API + Python app + MCP server over stdio")

if "history" not in st.session_state:
    st.session_state.history = []

if "gemini_previous_interaction_id" not in st.session_state:
    st.session_state.gemini_previous_interaction_id = None

if st.sidebar.button("Clear chat"):
    st.session_state.history = []
    st.session_state.gemini_previous_interaction_id = None
    st.rerun()

for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("trace"):
            with st.expander("How did this reply happen?"):
                for step in message["trace"]:
                    st.write(f"- {step}")

prompt = st.chat_input("Say hi or ask me to add two numbers")

if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                reply, trace, interaction_id = asyncio.run(
                    get_bot_reply(
                        prompt,
                        st.session_state.gemini_previous_interaction_id,
                    )
                )

                st.markdown(reply)

                with st.expander("How did this reply happen?", expanded=True):
                    for step in trace:
                        st.write(f"- {step}")

                st.session_state.gemini_previous_interaction_id = interaction_id
                st.session_state.history.append(
                    {
                        "role": "assistant",
                        "content": reply,
                        "trace": trace,
                    }
                )
            except Exception as error:
                st.error(f"Something went wrong: {error}")