import asyncio
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from mcp import ClientSession
from mcp.client.sse import sse_client

load_dotenv()

gemini_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

async def main():
    sse_url = "http://localhost:8050/sse"

    print(f"Connecting to Docker MCP Server at {sse_url}...")
    async with sse_client(url=sse_url) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            
            mcp_tools = await session.list_tools()
            print(f"✅ Connected! Available MCP Tools: {[t.name for t in mcp_tools.tools]}\n")

            gemini_tools = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=tool.name,
                            description=tool.description,
                            parameters=tool.input_schema,
                        )
                        for tool in mcp_tools.tools
                    ]
                )
            ]

            while True:
                user_query = input("\nYou (ask about your PDF, or type 'exit'): ")
                if user_query.lower() == "exit":
                    break

                response = gemini_client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=user_query,
                    config=types.GenerateContentConfig(tools=gemini_tools),
                )

                if response.function_calls:
                    for tool_call in response.function_calls:
                        print(f"🤖 [Gemini calling Docker MCP Tool: {tool_call.name} with {tool_call.args}]")
                        
                        mcp_result = await session.call_tool(tool_call.name, arguments=tool_call.args)
                        retrieved_text = mcp_result.content[0].text

                        final_response = gemini_client.models.generate_content(
                            model="gemini-3.5-flash-lite",
                            contents=[
                                user_query,
                                response.candidates[0].content,
                                types.Content(
                                    role="user",
                                    parts=[
                                        types.Part.from_function_response(
                                            name=tool_call.name,
                                            response={"result": retrieved_text},
                                        )
                                    ],
                                ),
                            ],
                        )
                        print(f"\nAI: {final_response.text}")
                else:
                    print(f"\nAI: {response.text}")

if __name__ == "__main__":
    asyncio.run(main())
