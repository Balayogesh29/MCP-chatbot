import asyncio
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters
from ollama import chat


async def main():
    server_file = Path(__file__).with_name("server.py")

    # The chatbot launches our MCP server as a local process using stdio.
    server = StdioServerParameters(
        command=sys.executable,
        args=[str(server_file)],
    )

    async with Client(server) as mcp:
        mcp_tools = (await mcp.list_tools()).tools

        # Give Ollama the MCP tools so the model can choose to call one.
        ollama_tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or tool.name,
                    "parameters": tool.input_schema,
                },
            }
            for tool in mcp_tools
        ]

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a friendly chatbot. "
                    "Use the add_numbers tool when asked to add numbers."
                ),
            }
        ]

        print("Chatbot ready. Type 'quit' to exit.")

        while True:
            user_text = input("You: ").strip()
            if user_text.lower() in {"quit", "exit"}:
                break

            messages.append({"role": "user", "content": user_text})
            response = chat(
                model="qwen3:1.7b",
                messages=messages,
                tools=ollama_tools,
            )
            messages.append(response.message)

            while response.message.tool_calls:
                for tool_call in response.message.tool_calls:
                    print(f"[Using MCP tool: {tool_call.function.name}]")
                    result = await mcp.call_tool(
                        tool_call.function.name,
                        tool_call.function.arguments,
                    )
                    result_text = "\n".join(
                        part.text
                        for part in result.content
                        if getattr(part, "text", None)
                    )
                    if not result_text:
                        result_text = str(
                            result.structured_content or "Tool returned no text."
                        )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_name": tool_call.function.name,
                            "content": result_text,
                        }
                    )

                response = chat(
                    model="qwen3:1.7b",
                    messages=messages,
                    tools=ollama_tools,
                )
                messages.append(response.message)

            print(f"Bot: {response.message.content}")


if __name__ == "__main__":
    asyncio.run(main())