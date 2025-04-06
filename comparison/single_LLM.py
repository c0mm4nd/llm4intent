import json
import os
import time
from typing import List
from openai import Client
from pydantic import BaseModel, Field

from LLM4Intent.common.utils import get_logger, try_validate_json
from LLM4Intent.tools.annotated import get_transaction, get_transaction_receipt


class Result(BaseModel):
    intents: List[str] = Field(description="The possible intent categories of the transaction")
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

    def classify(self, transaction_hash: dict) -> str:
        iteration = 0  # TODO: use a iteration with tools

        fact = get_tx_feature(transaction_hash)

        while True:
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
                        {
                            "role": "user",
                            "content": """
Given the transaction hash: {transaction_hash}

The transaction information is:
{fact}

Please classify the intent of the transaction based on the provided information.

The response MUST be in the following JSON schema:

{result_schema}

Make sure your response is ONE valid JSON that follows this schema exactly
                        """.format(
                                transaction_hash=transaction_hash,
                                fact=fact,
                                result_schema=Result.model_json_schema(),
                            ).strip(),
                        },
                    ],
                )
                print(completion)
                response = completion.choices[0].message.content

                results = [
                    try_validate_json(Result, no_prefix.strip("\n```"))
                    for no_prefix in response.split("```json\n")
                    if no_prefix and '"$defs"' not in no_prefix and "```" in no_prefix
                ]
                existing_results = [result for result in results if result]
                if not existing_results:
                    raise ValueError(
                        "No valid JSON found in the response {}".format(response)
                    )
                # else return the first non-None
                result = existing_results[0]

                break
            except Exception as e:
                print(f"Error in building result: {e}")
                time.sleep(10)

                continue

        os.makedirs("single_results", exist_ok=True)
        with open(f"single_results/{transaction_hash}.json", "w") as f:
            f.write(result.model_dump_json(indent=4))


if __name__ == "__main__":
    client = Client()
    classifier = Classifier("grok-2-latest", client)

    labelled_txs = json.load(open("labelled_txs.json"))
    txs = [tx["Tx"] for tx in labelled_txs]

    for tx in txs:
        if os.path.exists(f"./single_results/{tx}.json"):
            print(f"Skipping {tx}")
            continue

        classifier.classify(tx)
