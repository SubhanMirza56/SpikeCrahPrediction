import os
import json
import pandas as pd

def display_project_results():
    print("=" * 80)
    print("       SPY MARKET PREDICTION AI - MODEL ACCURACY & EVALUATION REPORT")
    print("=" * 80)

    # 1. Leaderboard CSV
    csv_path = os.path.join("artifacts", "model_leaderboard.csv")
    if os.path.exists(csv_path):
        print("\n[+] 1. MODEL PERFORMANCE LEADERBOARD (Out-of-Time Test Set - 1,554 Samples):")
        df_lb = pd.read_csv(csv_path)
        # Format table nicely
        print(df_lb.to_string(index=False))
    else:
        print("[!] Leaderboard CSV not found.")

    # 2. Evaluation Metrics JSON
    json_path = os.path.join("artifacts", "evaluation_metrics.json")
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            metrics = json.load(f)

        print("\n" + "=" * 80)
        print("[+] 2. DETAILED PER-CLASS METRICS (Precision, Recall, F1-Score):")
        print("=" * 80)
        for model_name, data in metrics.items():
            acc = data.get("accuracy", 0) * 100
            macro_f1 = data.get("macro_f1", 0)
            print(f"\n>>> Model: {model_name.upper()} | Accuracy: {acc:.2f}% | Macro F1: {macro_f1:.4f}")
            
            rep = data.get("classification_report", {})
            for cls_name in ["CRASH", "NEUTRAL", "SPIKE"]:
                if cls_name in rep:
                    p = rep[cls_name].get("precision", 0) * 100
                    r = rep[cls_name].get("recall", 0) * 100
                    f1 = rep[cls_name].get("f1-score", 0)
                    supp = rep[cls_name].get("support", 0)
                    print(f"    - {cls_name:<8} -> Precision: {p:5.1f}% | Recall: {r:5.1f}% | F1: {f1:.4f} (Samples: {int(supp)})")

    # 3. Champion Model Meta
    meta_path = os.path.join("artifacts", "champion_model_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            champ = json.load(f)
        print("\n" + "=" * 80)
        print(f"[*] SELECTED CHAMPION MODEL: {champ.get('best_model_name', '').upper()} ({champ.get('best_model_type', '')})")
        print(f"    Test Accuracy: {champ.get('accuracy', 0)*100:.2f}% | Macro F1: {champ.get('macro_f1', 0):.4f}")
        print("=" * 80 + "\n")

if __name__ == "__main__":
    display_project_results()
