import json
import os
import torch
import numpy as np
from typing import List, Dict, Union
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from pydantic import BaseModel, Field

from LLM4Intent.common.utils import get_logger
from LLM4Intent.tools.annotated import get_transaction, get_transaction_receipt

# Configure logger
logger = get_logger(__name__)

class Result(BaseModel):
    intents: List[str] = Field(description="The possible intent categories of the transaction")
    reason: str = Field(description="The reasoning for the assigned intent categories")

class EthereumTransactionDataset(Dataset):
    def __init__(self, transactions, labels, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.texts = transactions
        self.labels = labels
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Convert dict of tensors to tensors and remove batch dimension
        item = {key: val.squeeze(0) for key, val in inputs.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.float)
        
        return item

def get_tx_feature(tx_hash) -> dict:
    """Retrieve transaction information and receipt from blockchain."""
    basic_transaction_info = get_transaction(tx_hash)
    receipt = get_transaction_receipt(tx_hash)

    tx_feature = {
        "transaction_hash": tx_hash,
        "transaction_info": basic_transaction_info,
        "receipt": receipt,
    }
    return tx_feature

def preprocess_transaction(tx_feature: dict) -> str:
    """Convert transaction feature dictionary to a formatted string for BERT input."""
    # Extract important fields from transaction
    tx_info = tx_feature["transaction_info"]
    receipt = tx_feature["receipt"]
    
    # Create a formatted string representation
    text = f"""
    Hash: {tx_feature['transaction_hash']}
    From: {tx_info.get('from', '')}
    To: {tx_info.get('to', '')}
    Value: {tx_info.get('value', '')}
    Gas: {tx_info.get('gas', '')}
    Gas Price: {tx_info.get('gasPrice', '')}
    Input Data: {tx_info.get('input', '')[:100]}
    Status: {receipt.get('status', '')}
    Gas Used: {receipt.get('gasUsed', '')}
    Block Number: {receipt.get('blockNumber', '')}
    """
    
    # Add logs summary if available
    if receipt.get('logs'):
        logs_summary = "\nLogs Summary:\n"
        for i, log in enumerate(receipt['logs'][:3]):  # Limit to first 3 logs
            logs_summary += f"Log {i}: Address: {log.get('address', '')}, Topics: {log.get('topics', [])[:2]}\n"
        text += logs_summary
    
    return text.strip()

class BERTClassifier:
    def __init__(self, model_path=None, device=None):
        """
        Initialize BERT classifier for Ethereum transaction intent classification.
        
        Args:
            model_path: Path to a pre-trained model, or None to initialize a new model
            device: Torch device to use, or None to auto-detect
        """
        self.name = "BERTClassifier"
        
        # Load intent categories
        with open("intent_cat.json", "r") as f:
            self.intent_categories = json.load(f)
        
        # Number of intent categories to classify
        self.num_labels = len(self.intent_categories)
        
        # Detect device
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize tokenizer and model
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        
        if model_path and os.path.exists(model_path):
            logger.info(f"Loading pre-trained model from {model_path}")
            self.model = BertForSequenceClassification.from_pretrained(model_path)
        else:
            logger.info("Initializing new BERT model")
            self.model = BertForSequenceClassification.from_pretrained(
                'bert-base-uncased',
                num_labels=self.num_labels,
                problem_type="multi_label_classification"
            )
        
        self.model.to(self.device)
        
        # Initialize threshold for positive class
        self.threshold = 0.5
    
    def train(self, train_texts, train_labels, val_texts=None, val_labels=None, 
              epochs=5, batch_size=8, learning_rate=2e-5, save_path="bert_eth_model"):
        """
        Train the BERT model on transaction data.
        
        Args:
            train_texts: List of preprocessed transaction texts
            train_labels: List of multi-hot encoded labels
            val_texts: Optional validation texts
            val_labels: Optional validation labels
            epochs: Number of training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate for optimizer
            save_path: Path to save the trained model
        """
        # Create dataset and dataloader
        train_dataset = EthereumTransactionDataset(train_texts, train_labels, self.tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Create validation dataloader if validation data is provided
        if val_texts and val_labels:
            val_dataset = EthereumTransactionDataset(val_texts, val_labels, self.tokenizer)
            val_loader = DataLoader(val_dataset, batch_size=batch_size)
        else:
            val_loader = None
        
        # Initialize optimizer
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        
        # Training loop
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in progress_bar:
                # Move batch to device
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                # Zero gradients
                optimizer.zero_grad()
                
                # Forward pass
                outputs = self.model(**{k: v for k, v in batch.items() if k != 'labels'})
                logits = outputs.logits
                
                # Calculate loss - BCEWithLogitsLoss for multi-label classification
                loss = torch.nn.BCEWithLogitsLoss()(logits, batch['labels'])
                
                # Backward pass
                loss.backward()
                
                # Update weights
                optimizer.step()
                
                # Update progress bar
                total_loss += loss.item()
                progress_bar.set_postfix({'loss': total_loss / (progress_bar.n + 1)})
            
            # Validation after each epoch
            if val_loader:
                self.model.eval()
                val_loss = 0
                all_preds = []
                all_labels = []
                
                with torch.no_grad():
                    for batch in val_loader:
                        batch = {k: v.to(self.device) for k, v in batch.items()}
                        outputs = self.model(**{k: v for k, v in batch.items() if k != 'labels'})
                        logits = outputs.logits
                        
                        # Calculate validation loss
                        loss = torch.nn.BCEWithLogitsLoss()(logits, batch['labels'])
                        val_loss += loss.item()
                        
                        # Get predictions
                        preds = torch.sigmoid(logits).cpu().numpy()
                        labels = batch['labels'].cpu().numpy()
                        
                        all_preds.extend((preds >= self.threshold).astype(int))
                        all_labels.extend(labels)
                
                # Calculate metrics
                accuracy = accuracy_score(np.array(all_labels).flatten(), np.array(all_preds).flatten())
                logger.info(f"Epoch {epoch+1}/{epochs}, Validation Loss: {val_loss/len(val_loader):.4f}, Accuracy: {accuracy:.4f}")
                
                self.model.train()
        
        # Save the trained model
        os.makedirs(save_path, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        logger.info(f"Model saved to {save_path}")
    
    def classify(self, transaction_hash: str) -> Result:
        """
        Classify the intent of a transaction.
        
        Args:
            transaction_hash: The hash of the Ethereum transaction to classify
            
        Returns:
            Result object with intent categories and reasoning
        """
        # Retrieve transaction data
        tx_feature = get_tx_feature(transaction_hash)
        
        # Preprocess transaction
        processed_tx = preprocess_transaction(tx_feature)
        
        # Tokenize input
        inputs = self.tokenizer(
            processed_tx,
            truncation=True,
            padding='max_length',
            max_length=512,
            return_tensors='pt'
        ).to(self.device)
        
        # Set model to evaluation mode
        self.model.eval()
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.sigmoid(logits).cpu().numpy()[0]
        
        # Get predicted classes based on threshold
        predicted_classes = [i for i, prob in enumerate(probs) if prob >= self.threshold]
        
        # Map indices to intent categories
        predicted_intents = [list(self.intent_categories.keys())[i] for i in predicted_classes]
        
        # Generate reasoning based on probabilities
        reasoning_parts = []
        for i, intent in enumerate(self.intent_categories.keys()):
            prob = probs[i]
            if prob >= self.threshold:
                confidence = "high" if prob > 0.8 else "moderate"
                reasoning_parts.append(f"{intent} (confidence: {confidence}, probability: {prob:.2f})")
        
        if not reasoning_parts:
            top_idx = np.argmax(probs)
            top_intent = list(self.intent_categories.keys())[top_idx]
            reasoning_parts.append(f"No intent reached threshold. Highest was {top_intent} with probability {probs[top_idx]:.2f}")
            predicted_intents = [top_intent]
        
        reason = "Classification reasoning: " + "; ".join(reasoning_parts)
        
        # Create result
        result = Result(intents=predicted_intents, reason=reason)
        
        # Save result to file
        os.makedirs("bert_results", exist_ok=True)
        with open(f"bert_results/{transaction_hash}.json", "w") as f:
            f.write(result.model_dump_json(indent=4))
        
        return result
    
    def generate_explanation(self, tx_feature: dict, predicted_intents: List[str]) -> str:
        """Generate an explanation for why certain intents were predicted."""
        # This is a placeholder - in a real implementation, this could be done with:
        # 1. A separate explainability model
        # 2. SHAP or LIME analysis
        # 3. Attention weights from BERT
        
        explanation = "Transaction analysis:\n"
        
        # Extract key transaction details
        tx_info = tx_feature["transaction_info"]
        receipt = tx_feature["receipt"]
        
        # Add basic transaction attributes
        explanation += f"- Sender: {tx_info.get('from', 'unknown')}\n"
        explanation += f"- Recipient: {tx_info.get('to', 'contract creation')}\n"
        explanation += f"- Value: {tx_info.get('value', '0')} wei\n"
        
        # Add intent-specific explanations
        for intent in predicted_intents:
            if intent == "TRANSFER":
                explanation += "- This appears to be a token or ETH transfer based on the transaction value and recipient.\n"
            elif intent == "SWAP":
                explanation += "- The transaction interacts with contract methods consistent with token swapping protocols.\n"
            elif intent == "LIQUIDITY":
                explanation += "- Activity suggests liquidity pool interaction.\n"
            # Add more intent explanations as needed
        
        return explanation

def prepare_training_data(labelled_txs_path="labelled_txs.json"):
    """
    Prepare training data from labelled transactions.
    
    Args:
        labelled_txs_path: Path to JSON file with labelled transactions
        
    Returns:
        texts: List of preprocessed transaction texts
        labels: List of multi-hot encoded labels
        label_map: Mapping from intent category to index
    """
    # Load labelled transactions
    with open(labelled_txs_path, "r") as f:
        labelled_txs = json.load(f)
    
    # Load intent categories
    with open("intent_cat.json", "r") as f:
        intent_categories = json.load(f)
    
    # Create label map
    label_map = {intent: i for i, intent in enumerate(intent_categories.keys())}
    
    texts = []
    labels = []
    
    # Process each transaction
    for tx_data in tqdm(labelled_txs, desc="Preparing data"):
        tx_hash = tx_data["Tx"]
        tx_intents = tx_data.get("Intents", [])
        
        try:
            # Get transaction data
            tx_feature = get_tx_feature(tx_hash)
            
            # Preprocess transaction
            processed_tx = preprocess_transaction(tx_feature)
            texts.append(processed_tx)
            
            # Create multi-hot encoded label
            label = [0] * len(intent_categories)
            for intent in tx_intents:
                if intent in label_map:
                    label[label_map[intent]] = 1
            
            labels.append(label)
            
        except Exception as e:
            logger.error(f"Error processing transaction {tx_hash}: {e}")
    
    return texts, labels, label_map

def main():
    # Load labelled transactions
    logger.info("Loading and preparing training data...")
    texts, labels, _ = prepare_training_data()
    
    # Split data into train and validation sets
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )
    
    logger.info(f"Training data size: {len(train_texts)}, Validation data size: {len(val_texts)}")
    
    # Initialize classifier
    classifier = BERTClassifier()
    
    # Train model
    logger.info("Training BERT model...")
    classifier.train(
        train_texts=train_texts,
        train_labels=train_labels,
        val_texts=val_texts,
        val_labels=val_labels,
        epochs=3,
        batch_size=8,
        save_path="bert_eth_model"
    )
    
    # Test on some transactions
    logger.info("Testing classifier on sample transactions...")
    with open("labelled_txs.json", "r") as f:
        labelled_txs = json.load(f)
    
    # Use a few transactions for testing
    test_txs = [tx["Tx"] for tx in labelled_txs[:5]]
    
    for tx_hash in test_txs:
        logger.info(f"Classifying transaction: {tx_hash}")
        result = classifier.classify(tx_hash)
        logger.info(f"Predicted intents: {result.intents}")
        logger.info(f"Reasoning: {result.reason}")

if __name__ == "__main__":
    main()