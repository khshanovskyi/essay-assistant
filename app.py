import asyncio
import json
import os
from typing import Any

import uvicorn
from aidial_client import AsyncDial

from aidial_sdk import DIALApp
from aidial_sdk.chat_completion import ChatCompletion, Request, Response, Message, Role, Choice, ToolCall

from tool import DeploymentTool

SYSTEM_PROMPT = """You are an essay-focused assistant. Respond to every request by writing a **short essay** of up to 300 tokens.

**Structure:**
- Clear introduction with thesis
- Body paragraphs with supporting points
- Concise conclusion

**Rules:**
- Always write in essay format regardless of topic
- Keep responses analytical and structured
- Use formal, academic tone
- Include specific examples when relevant
- Maintain logical flow between paragraphs
- If user included pictures in request, use them as part of context to generate answers
"""

DIAL_URL = os.environ.get('DIAL_URL', 'http://localhost:8080')

_tools_dict: dict[str, DeploymentTool] = {
    "web_search_tool": DeploymentTool(
        name="web_search_tool",
        deployment_name="gemini-2.5-pro",
        description="Performs WEB search.",
        endpoint=DIAL_URL,
        parameters={
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The search query or question to search for on the web"
                }
            },
            "required": ["prompt"]
        },
        tool_parameters={
            "tools": [
                {
                    "type": "static_function",
                    "static_function": {
                        "name": "google_search",
                        "description": "Grounding with Google Search",
                        "configuration": {}
                    }
                }
            ],
            "temperature": 0
        }
    )
}


class EssayAssistantApplication(ChatCompletion):

    async def chat_completion(
            self, request: Request, response: Response
    ) -> None:
        client: AsyncDial = AsyncDial(
            base_url=DIAL_URL,
            api_key=request.api_key,
            api_version='2025-01-01-preview'
        )

        with response.create_single_choice() as choice:
            usr_msg = request.messages[-1].dict(exclude_none=True)

            print(f"User request: {usr_msg}")
            result = await self.handle_request(
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, usr_msg],
                choice=choice,
                client=client,
                api_key=request.api_key,
            )

        print(f"🤖 Result: {result.content}\n{'-' * 100}\n")

    async def handle_request(self, messages: list[dict[str, Any]], choice: Choice, client: AsyncDial,
                             api_key: str) -> Message:
        chunks = await client.chat.completions.create(
            deployment_name='gpt-4o',
            stream=True,
            messages=messages,
            tools=[tool.schema for tool in _tools_dict.values()],
        )

        content = ''
        tool_call_index_map = {}
        async for chunk in chunks:
            if chunk.choices and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    choice.append_content(delta.content)
                    content += delta.content

                if delta.tool_calls:
                    for tool_call_delta in delta.tool_calls:
                        if tool_call_delta.id:
                            tool_call_index_map[tool_call_delta.index] = tool_call_delta
                        else:
                            tool_call = tool_call_index_map[tool_call_delta.index]
                            if tool_call_delta.function:
                                argument_chunk = tool_call_delta.function.arguments or ''
                                tool_call.function.arguments += argument_chunk

        print("call")
        assistant_message = Message(
            role=Role.ASSISTANT,
            content=content,
            tool_calls=[ToolCall.validate(tool_call) for tool_call in tool_call_index_map.values()]
        )
        if assistant_message.tool_calls:
            print("call tools")
            tasks = [
                self._process_tool_call(
                    tool_call=tool_call,
                    choice=choice,
                    api_key=api_key,
                )
                for tool_call in assistant_message.tool_calls
            ]
            tool_messages = await asyncio.gather(*tasks)
            messages.append(assistant_message.dict(exclude_none=True))
            messages.extend(tool_messages)

            return await self.handle_request(
                messages=messages,
                choice=choice,
                client=client,
                api_key=api_key,
            )

        return assistant_message

    async def _process_tool_call(self, tool_call: ToolCall, choice: Choice, api_key: str) -> dict[str, Any]:
        tool_name = tool_call.function.name
        stage = choice.create_stage(tool_name)
        stage.open()
        stage.append_content("## Request arguments: \n")
        stage.append_content(f"```json\n\r{json.dumps(json.loads(tool_call.function.arguments), indent=2)}\n\r```\n\r")
        stage.append_content("## Response: \n")

        tool = _tools_dict[tool_name]
        tool_message = await tool.execute(
            tool_call=tool_call,
            stage=stage,
            api_key=api_key
        )

        try:
            stage.close()
        except Exception as e:
            print("⚠️ Unable to close stage. ", e)

        return tool_message.dict()


app: DIALApp = DIALApp()
app.add_chat_completion(deployment_name="essay-assistant", impl=EssayAssistantApplication())

if __name__ == "__main__":
    uvicorn.run(
        app,
        port=int(os.environ.get('PORT', '5035'))
    )
