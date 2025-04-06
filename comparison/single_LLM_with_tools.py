import json
import os
import time
from typing import List
from openai import Client
from openai.types.chat import ChatCompletionMessage
from pydantic import BaseModel, Field

from LLM4Intent.common.utils import convert_tool, get_logger, try_validate_json
from LLM4Intent.tools.annotated import *


all_available_tools = [
    get_transaction,
    get_transaction_receipt,
    get_transaction_trace,  # maybe too large for some model
    get_address_label,
    get_address_transactions_within_block_number_range,
    get_address_eth_balance_at_block_number,
    get_address_token_balance_at_block_number,
    get_address_token_transfers_within_block_number_range,
    get_contract_code_at_block_number,
    get_contract_storage_at_block_number,
    get_token_transfers_within_block_number_range,
    get_contract_creation,
    get_contract_ABI,
    get_contract_basic_info,
    get_contract_source_code,
    get_contract_code_at_block_number,
    get_function_signature,
    get_event_signature,
    get_transaction_time,
    search_webpages,
    extract_webpage_info_by_urls,
]


class Result(BaseModel):
    intents: List[str] = Field(
        description="The possible intent categories of the transaction"
    )
    reason: str = Field(description="The reasoning for the assigned intent categories")


def get_tx_feature(tx_hash) -> dict:
    basic_transaction_info = get_transaction(tx_hash)  # a json
    receipt = get_transaction_receipt(tx_hash)  # a json

    tx_text_feature = {
        "transaction_hash": tx_hash,
        "transaction_info": basic_transaction_info,
        "receipt": receipt,
    }
    return tx_text_feature

def jsonable(string: str):
    try:
        json.loads(string)
        return True
    except:
        return False

class Classifier:
    def __init__(self, model: str, client: Client):
        self.name = "SingleClassifier"
        self.model = model
        self.client = client

        self.intent_cat = json.load(open("intent_cat.json"))

        self.system_message = """
ROLE: you are a classifier for identifying the intent of an Ethereum transaction.
ACTION: classify the intent of the transaction based on the provided information.

The intent categories are:
{intent_categories}

"""
        self.converted_tools = [convert_tool(tool) for tool in all_available_tools]
        self.tool_map = {tool.__name__: tool for tool in all_available_tools}

    def call_tools(self, response: ChatCompletionMessage) -> list:
        tool_messages = [
            response.to_dict(),
        ]

        for tool_call in response.tool_calls:
            tool_name = tool_call.function.name
            tool_args = json.loads(tool_call.function.arguments)

            tool = self.tool_map.get(tool_name)
            if tool:
                try:
                    result = tool(**tool_args)
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps(result),
                        }
                    )
                except Exception as e:
                    error_message = (
                        f"Error in tool {tool_name} with args {tool_args}: {str(e)}"
                    )
                    self.log.error(error_message)
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": error_message,
                        }
                    )
            else:
                raise ValueError(f"Tool {tool_name} not found in tool map")

        return tool_messages

    def classify(self, transaction_hash: dict) -> str:
        iteration = 0  # TODO: use a iteration with tools

        fact = get_tx_feature(transaction_hash)

        chat_history = [
            {
                "role": "user",
                "content": """
Given the transaction hash: {transaction_hash}

The transaction information is:
{fact}

Tools are available for you to retrieve more information about the transaction, you can use them by calling the tool with the tool_calls.

When you get enough information, please classify the intent of the transaction based on the provided information.

The response MUST be in the following JSON schema:

{result_schema}

Make sure your response is ONE valid JSON that follows this schema exactly
                        """.format(
                    transaction_hash=transaction_hash,
                    fact=fact,
                    result_schema=Result.model_json_schema(),
                ).strip(),
            },
        ]

        while iteration < 10:
            try:
                completion = self.client.chat.completions.create(
                    temperature=0,
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": self.system_message.format(
                                intent_categories=self.intent_cat
                            ),
                        },
                        *chat_history,
                    ],
                    tools=self.converted_tools,
                )
                print(completion)
                response = completion.choices[0].message
                if response.tool_calls:
                    print("Tool calls detected")
                    # Process tool calls and add results to conversation
                    tool_messages = self.call_tools(response)
                    chat_history.extend(
                        tool_messages,
                    )  # Skip the first item as it's the assistant's message already in conversation
                    chat_history.append(
                        {
                            "role": "user",
                            "content": """
Tools are available for you to retrieve more information about the transaction, you can use them by calling the tool with the tool_calls.

When you get enough information, please classify the intent of the transaction based on the provided information.

The response MUST be in the following JSON schema:

{result_schema}

Make sure your response is ONE valid JSON that follows this schema exactly""".format(
                                result_schema=Result.model_json_schema()
                            ),
                        },
                    )
                    iteration += 1
                    continue
                else:
                    if jsonable(response.content) and "intents" in json.loads(response.content) and "reason" in json.loads(response.content):
                        result = json.loads(response.content)
                    else:
                        results = [
                            try_validate_json(Result, no_prefix.strip("\n```"))
                            for no_prefix in response.content.split("```json\n")
                            if no_prefix
                            and '"$defs"' not in no_prefix
                            and "```" in no_prefix
                        ]
                        existing_results = [result for result in results if result]
                        if not existing_results:
                            raise ValueError(
                                "No valid JSON found in the response {}".format(
                                    response.content
                                )
                            )
                        # else return the first non-None
                        result = existing_results[0]

                    break
            except Exception as e:
                print(f"Error in building result: {e}")
                chat_history.append(
                    {
                        "role": "user",
                        "content": f"Error in building result: \n{str(e)} \nPlease retry and ensure the JSON schema is correct: \n{Result.model_json_schema()}",
                    }
                )
                time.sleep(10)

                iteration += 1
                continue

        os.makedirs("single_with_tools_results", exist_ok=True)
        with open(f"single_with_tools_results/{transaction_hash}.json", "w") as f:
            if hasattr(result, "model_dump_json"):
                f.write(result.model_dump_json(indent=4))
            else:
                json.dump(result, f, indent=4)


if __name__ == "__main__":
    client = Client()
    classifier = Classifier("grok-2-latest", client)

    labelled_txs = json.load(open("labelled_txs.json"))
    txs = [tx["Tx"] for tx in labelled_txs]

    for tx in txs:
        if os.path.exists(f"./single_with_tools_results/{tx}.json"):
            print(f"Skipping {tx}")
            continue

        classifier.classify(tx)
