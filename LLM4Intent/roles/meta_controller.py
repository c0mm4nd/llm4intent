import os
import time
from openai import Client
from pydantic import BaseModel, Field

from LLM4Intent.common.utils import convert_tool, get_logger


class Perspective(BaseModel):
    name: str = Field(description="The name of the perspective")
    description: str = Field(
        description="The description of the perspective, explaining the focus of the analysis",
    )
    prompt: str = Field(
        description="The prompt for the perspective, helping the analytics to analyze the transaction better and more effectively from this perspective",
    )
    tool_suggestions: list[str] = Field(
        description="The list of tools used in the perspective, providing suggestions for the analytics",
    )
    tips: list[str] = Field(
        description="The tips for the perspective, guiding the analytics to analyze the transaction more effectively",
    )


class MetaPlan(BaseModel):
    perspectives: list[Perspective] = Field(
        description="The list of perspectives for the analysis"
    )


class MetaController:
    def __init__(self, model: str, client: Client, transaction_hash: str):
        self.name = "MetaController"
        self.model = model
        self.client = client
        self.transaction_hash = transaction_hash

        self.system_message = """
ROLE: You are the meta controller for bootstrapping the blockchain transaction intent analysis. You are responsible for building the analysis pipeline and coordinating the analysis perspectives.
""".strip()
        self.human_message = """
To analyze the intent behind the Ethereum transaction {transaction_hash}, we have assembled the team with as many as possible domain expert analysts.
Based on your expertise, please devise a structured plan for each analyst to follow. The plan should include multiple perspectives, each with be auto assigned to a specific agent.
Each task should include a detailed prompt to guide the analysts effectively.

Key Considerations:
- Smart Contract Behavior: Examine the transaction from a smart contract perspective, including interactions, functions called, and contract-specific details.
- Anomaly Detection: Identify any irregularities or suspicious patterns in the transaction.
- Off-Chain Situation: Assess the broader market situation and external factors that might influence the transaction.
- On-Chain Context: Investigate the transaction's historical context, including fund sources, prior movements, and associated addresses.

Known Tools:
{tools}

REQUIREMENTS for ALL analysts:
- ALL ANALYTICS SHOULD NEVER DECODE the raw data directly by yourself, ALWAYS USE the tools provided!
- When encountering Transfer Events, retrieve Token Info using get_contract_basic_info_from_jsonrpc.
- When encountering Smart Contracts, use get_contract_ABI to get the contract's functions and events.
- Only classify Swap or Swap-like Events as token exchanges; do not assume two Transfer Events constitute an exchange.
- Off-Chain Considerations Must be relevant to the token in the transaction, and Do not infer intent unless there's significant news or a direct impact.
- The abnormality perspective analyst should not assume normal intent beyond detected anomalies.

The response must be in the following JSON format:
{meta_plan_schema}
Make sure your response is valid JSON that follows this schema exactly.
""".strip()
        self.log = get_logger("MetaController", transaction_hash)

    def build_meta_plan(self, tools: list) -> MetaPlan:
        messages = [
            {"role": "system", "content": self.system_message},
            {
                "role": "user",
                "content": self.human_message.format(
                    transaction_hash=self.transaction_hash,
                    tools=[convert_tool(tool) for tool in tools],
                    meta_plan_schema=MetaPlan.model_json_schema(),
                ),
            },
        ]
        while True:
            try:
                completion = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=1
                )
                response = completion.choices[0].message.content

                self.log.info("Meta plan response: %s", response)

                plan_data = response.strip("```json\n").strip("\n```")
                plan = MetaPlan.model_validate_json(plan_data)
                break
            except Exception as e:
                self.log.error("Error in building meta plan: %s", e)
                time.sleep(10)

                continue

        os.makedirs("outputs", exist_ok=True)
        with open(f"outputs/{self.transaction_hash}_meta_plan.json", "w") as f:
            f.write(plan.model_dump_json(indent=4))

        return plan
