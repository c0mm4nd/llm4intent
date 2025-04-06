import json
import os
import re
from collections import defaultdict
from typing import List, Dict, Set, Tuple

def normalize_intent(intent: str) -> str:
    """
    Normalize intent string by extracting just the ID part.
    Examples:
    "1.1.1 Spot Trading Profit" -> "1.1.1"
    "1.1.1" -> "1.1.1"
    "1-Investment or Speculative Profit" -> "1"
    """
    # Extract the ID part (numbers with dots or single number with dash)
    match = re.match(r'^((\d+(\.\d+)*)|(\d+-[^-]+))', intent.strip())
    if match:
        # If it's a format like "1-Investment", return just the number
        if '-' in match.group(1):
            return match.group(1).split('-')[0]
        return match.group(1)
    return intent  # Return original if no match

def load_ground_truth(file_path: str) -> Dict[str, Set[str]]:
    """Load the ground truth labels from the labelled_txs.json file."""
    with open(file_path, 'r') as f:
        labelled_txs = json.load(f)
    
    ground_truth = {}
    for tx_data in labelled_txs:
        tx_hash = tx_data.get("Tx")
        if not tx_hash:
            continue
        
        # Collect all intent categories (L1, L2, L3)
        intents = set()
        for level in ["Intent Category L1", "Intent Category L2", "Intent Category L3"]:
            if level in tx_data and tx_data[level]:
                # Normalize each intent to just its ID
                intents.update(normalize_intent(intent) for intent in tx_data[level])
        
        ground_truth[tx_hash] = intents
    
    return ground_truth

def load_llm_predictions(results_dir: str) -> Dict[str, Set[str]]:
    """Load LLM predictions from the single_results directory."""
    predictions = {}
    
    for filename in os.listdir(results_dir):
        if not filename.endswith('.json'):
            continue
        
        tx_hash = filename.replace('.json', '')
        file_path = os.path.join(results_dir, filename)
        
        try:
            with open(file_path, 'r') as f:
                result = json.load(f)
                
            # Extract intents from the result and normalize them
            if 'intents' in result:
                predictions[tx_hash] = set(normalize_intent(intent) for intent in result['intents'])
        except Exception as e:
            print(f"Error loading prediction for {tx_hash}: {e}")
    
    return predictions

def calculate_metrics(ground_truth: Dict[str, Set[str]], predictions: Dict[str, Set[str]]) -> Tuple[float, float, float]:
    """Calculate precision, recall, and F1-score."""
    total_true_positives = 0
    total_predicted = 0
    total_actual = 0
    
    for tx_hash, true_intents in ground_truth.items():
        if tx_hash not in predictions:
            print(f"Warning: No prediction found for transaction {tx_hash}")
            continue
        
        predicted_intents = predictions[tx_hash]
        
        true_positives = len(true_intents.intersection(predicted_intents))
        total_true_positives += true_positives
        total_predicted += len(predicted_intents)
        total_actual += len(true_intents)
    
    precision = total_true_positives / total_predicted if total_predicted > 0 else 0
    recall = total_true_positives / total_actual if total_actual > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    acc = total_true_positives / total_actual if total_actual > 0 else 0
    print(f"Accuracy: {acc:.4f}")
    
    return precision, recall, f1

def evaluate_by_level(ground_truth: Dict[str, Dict[str, Set[str]]], predictions: Dict[str, Set[str]]) -> Dict[str, Tuple[float, float, float]]:
    """Evaluate predictions at different intent category levels (L1, L2, L3)."""
    pass  # This is a placeholder for a more detailed evaluation by intent levels if needed

def get_confusion_matrix(ground_truth: Dict[str, Set[str]], predictions: Dict[str, Set[str]]) -> Dict[str, Dict[str, int]]:
    """Generate confusion matrix for intents."""
    all_intents = set()
    for intents in ground_truth.values():
        all_intents.update(intents)
    for intents in predictions.values():
        all_intents.update(intents)
    
    # Initialize confusion dictionary for each intent
    intent_confusion = defaultdict(lambda: {"true_positive": 0, "false_positive": 0, "false_negative": 0})
    
    for tx_hash, true_intents in ground_truth.items():
        if tx_hash not in predictions:
            # Count all as false negatives if no prediction exists
            for intent in true_intents:
                intent_confusion[intent]["false_negative"] += 1
            continue
        
        predicted_intents = predictions[tx_hash]
        
        # Count true positives and false negatives
        for intent in true_intents:
            if intent in predicted_intents:
                intent_confusion[intent]["true_positive"] += 1
            else:
                intent_confusion[intent]["false_negative"] += 1
        
        # Count false positives
        for intent in predicted_intents:
            if intent not in true_intents:
                intent_confusion[intent]["false_positive"] += 1
    
    return intent_confusion

def print_evaluation_results(precision: float, recall: float, f1: float, confusion_matrix: Dict[str, Dict[str, int]]):
    """Print evaluation results."""
    print("\n===== OVERALL METRICS =====")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    
    print("\n===== INTENT-LEVEL METRICS =====")
    print(f"{'Intent':<40} {'Precision':<10} {'Recall':<10} {'F1':<10}")
    print("-" * 70)
    
    for intent, metrics in confusion_matrix.items():
        tp = metrics["true_positive"]
        fp = metrics["false_positive"]
        fn = metrics["false_negative"]
        
        intent_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        intent_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        intent_f1 = 2 * intent_precision * intent_recall / (intent_precision + intent_recall) if (intent_precision + intent_recall) > 0 else 0
        
        print(f"{intent:<40} {intent_precision:.4f}   {intent_recall:.4f}   {intent_f1:.4f}")

def main():
    # Paths
    labelled_txs_path = "/data/LLM4Intent/labelled_txs.json"
    results_dir = "/data/LLM4Intent/single_with_tools_results"
    
    # Load data
    print("Loading ground truth labels...")
    ground_truth = load_ground_truth(labelled_txs_path)
    print(f"Loaded {len(ground_truth)} labelled transactions")
    
    print("Loading LLM predictions...")
    predictions = load_llm_predictions(results_dir)
    print(f"Loaded {len(predictions)} prediction results")
    
    # For debugging: Print some examples of normalized intents
    if ground_truth and predictions:
        sample_tx = next(iter(ground_truth.keys()))
        if sample_tx in predictions:
            print("\nExample of normalized intents:")
            print(f"Ground truth for {sample_tx}: {ground_truth[sample_tx]}")
            print(f"Predictions for {sample_tx}: {predictions[sample_tx]}")
    
    # Calculate metrics
    print("Calculating evaluation metrics...")
    precision, recall, f1 = calculate_metrics(ground_truth, predictions)
    
    # Get confusion matrix
    confusion_matrix = get_confusion_matrix(ground_truth, predictions)
    
    # Print results
    print_evaluation_results(precision, recall, f1, confusion_matrix)
    
    # Save results to file
    results = {
        "overall": {
            "precision": precision,
            "recall": recall,
            "f1": f1
        },
        "intent_metrics": {
            intent: {
                "true_positive": metrics["true_positive"],
                "false_positive": metrics["false_positive"],
                "false_negative": metrics["false_negative"]
            }
            for intent, metrics in confusion_matrix.items()
        }
    }
    
    with open("/data/LLM4Intent/comparison/evaluation_results.json", "w") as f:
        json.dump(results, f, indent=4)
    
    print(f"Results saved to /data/LLM4Intent/comparison/evaluation_results.json")

if __name__ == "__main__":
    main()
