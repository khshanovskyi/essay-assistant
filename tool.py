import json
from typing import Any

from aidial_client import AsyncDial
from aidial_client.types.chat import ToolParam, FunctionParam
from pydantic import StrictStr

from aidial_sdk.chat_completion import Stage, Message, Role, ToolCall


class DeploymentTool:

    def __init__(
            self,
            name: str, deployment_name: str,
            description: str,
            parameters: dict[str, Any],
            tool_parameters: dict[str, Any],
            endpoint: str,
    ) -> None:
        self.name = name
        self.deployment_name = deployment_name
        self.description = description
        self.parameters = parameters
        self.tool_parameters = tool_parameters
        self.endpoint = endpoint

    async def execute(self, tool_call: ToolCall, stage: Stage, api_key: str) -> Message:
        client: AsyncDial = AsyncDial(
            base_url=self.endpoint,
            api_key=api_key,
            api_version='2025-01-01-preview',
        )

        arguments = json.loads(tool_call.function.arguments)
        prompt = arguments.get("prompt")
        del arguments["prompt"]
        chunks = await client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            deployment_name=self.deployment_name,
            extra_body={
                "custom_fields": {
                    "configuration": {**arguments}
                }
            },
            **self.tool_parameters,
        )

        content = ''
        async for chunk in chunks:
            if chunk.choices and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta
                if delta:
                    if delta.content:
                        stage.append_content(delta.content)
                        content += delta.content

        return Message(
            role=Role.TOOL,
            content=StrictStr(content),
            tool_call_id=StrictStr(tool_call.id),
        )

    @property
    def schema(self) -> ToolParam:
        return ToolParam(
            type="function",
            function=FunctionParam(
                name=self.name,
                description=self.description,
                parameters=self.parameters
            )
        )
