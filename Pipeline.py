import os
import sys
import time
import json
import pandas as pd
import numpy as np

from src.config import ARTIFACTS_DIR, PLOTS_DIR, SEED
from src.data_pipeline import get_processed_aligned_data
from src.feature_engineering import FeatureEngineer
from src.dataset_splitter import DatasetSplitter
from src.models_ml import ClassicalMLModels
from src.models_dl import FinBERTTextClassifier, FinancialMultimodalNet, DeepLearningTrainer
from src.evaluate import evaluate_all_models
from src.inference import NewsMarketPredictor

def run_complete_pipeline(sample_size=10000, use_cache=True):
    start_time = time.time()
    print("==========================================================================")
    print("      END-TO-END FINANCIAL NEWS NLP & SPY PREDICTION PIPELINE             ")
    print("==========================================================================")

    cache_dir = os.path.join(ARTIFACTS_DIR, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_aligned_path = os.path.join(cache_dir, "df_aligned.parquet")
    cache_features_path = os.path.join(cache_dir, "X_features.parquet")

    # 1. Data Ingestion & SPY Market Alignment
    if use_cache and os.path.exists(cache_aligned_path):
        print(f"[+] Loading cached aligned news & market data from {cache_aligned_path}...")
        df_aligned = pd.read_parquet(cache_aligned_path)
    else:
        df_aligned = get_processed_aligned_data(sample_size=sample_size)
        try:
            df_aligned.to_parquet(cache_aligned_path)
        except Exception:
            pass

    # 2. Feature Engineering
    fe = FeatureEngineer()
    if use_cache and os.path.exists(cache_features_path):
        print(f"[+] Loading cached engineered feature matrix from {cache_features_path}...")
        X_raw = pd.read_parquet(cache_features_path)
        y_raw = df_aligned['target'].values
    else:
        print("\n[+] Step 2: Extracting NLP, Market, Time, and Interaction Features...")
        X_raw = fe.build_feature_matrix(df_aligned, is_training=True)
        y_raw = df_aligned['target'].values
        try:
            X_raw.to_parquet(cache_features_path)
        except Exception:
            pass

    print(f"    Feature Matrix Shape: {X_raw.shape} ({X_raw.shape[1]} features extracted)")

    # 3. Chronological Split & Leakage Audit
    print("\n[+] Step 3: Performing Chronological Train / Val / Test Split & Leakage Audit...")
    splitter = DatasetSplitter()
    splits = splitter.chronological_split(df_aligned, X_raw, y_raw)

    X_train, y_train, df_train = splits['train']
    X_val, y_val, df_val = splits['val']
    X_test, y_test, df_test = splits['test']

    # 4. Data Augmentation (SMOTE on Training Split)
    print("\n[+] Step 4: Applying SMOTE Data Augmentation on Training partition...")
    X_train_aug, y_train_aug = fe.augment_training_data(X_train, y_train)

    # 5. Train Classical Machine Learning Models
    print("\n[+] Step 5: Training Machine Learning Models (Logistic Regression, LightGBM, XGBoost)...")
    ml_engine = ClassicalMLModels()
    ml_models, ml_val_scores = ml_engine.train_all(X_train_aug, y_train_aug, X_val, y_val)

    # 6. Train Deep Learning Models (PyTorch FinBERT & Multimodal Fusion)
    print("\n[+] Step 6: Training Deep Learning Models (FinBERT Text Classifier & Multimodal Fusion Net)...")
    dl_trainer = DeepLearningTrainer()
    dl_models = {}

    # FinBERT Text Classifier
    net_finbert = FinBERTTextClassifier(input_dim=X_train.shape[1])
    trained_finbert, _ = dl_trainer.train_model(
        net_finbert, 'finbert_text',
        X_train_aug, y_train_aug, X_val, y_val,
        epochs=30, batch_size=64, lr=0.001
    )
    dl_models['finbert_text'] = trained_finbert

    # Financial Multimodal Fusion Network
    net_multimodal = FinancialMultimodalNet(total_dim=X_train.shape[1])
    trained_multimodal, _ = dl_trainer.train_model(
        net_multimodal, 'multimodal_fusion',
        X_train_aug, y_train_aug, X_val, y_val,
        epochs=30, batch_size=64, lr=0.001
    )
    dl_models['multimodal_fusion'] = trained_multimodal

    # 7. Model Evaluation, Benchmarking & Confusion Matrices
    print("\n[+] Step 7: Evaluating All Models on Out-of-Time Test Set...")
    leaderboard, eval_results, champion_name = evaluate_all_models(
        X_test, y_test,
        ml_models=ml_models,
        dl_trainer=dl_trainer,
        dl_models=dl_models
    )

    # 8. Real-time Inference Verification
    print("\n[+] Step 8: Verifying Live Real-time Prediction Engine on Sample Financial Headlines...")
    predictor = NewsMarketPredictor()

    test_headlines = [
        ("Federal Reserve cuts interest rates by 50bps as inflation cools down rapidly", "Markets surged with tech and banking stocks leading the rally into new all-time highs."),
        ("Tech giant reports massive revenue miss and slashes forward guidance amid rising supply chain crisis", "Shares collapsed in extended trading as analysts downgraded the stock citing severe margin deterioration and loss."),
        ("Treasury yields steady following routine 10-year bond auction with moderate investor demand", "Yields fluctuated within a narrow 2 bps range with no major catalyst driving institutional positioning.")
    ]

    for title, summary in test_headlines:
        pred = predictor.predict(title=title, summary=summary)
        print(f"\nHeadline: \"{title}\"")
        print(f" -> Predicted Market Movement: [{pred['prediction']}] (Confidence: {pred['confidence']*100:.1f}%)")
        print(f" -> Probabilities: CRASH: {pred['probabilities']['CRASH']*100:.1f}% | NEUTRAL: {pred['probabilities']['NEUTRAL']*100:.1f}% | SPIKE: {pred['probabilities']['SPIKE']*100:.1f}%")
        print(f" -> VADER Sentiment: {pred['features_summary']['vader_compound']:+.2f} | NER Entities: {pred['features_summary']['ner_entities_found']}")

    elapsed = time.time() - start_time
    print(f"\n[OK] PIPELINE EXECUTION COMPLETED SUCCESSFULLY IN {elapsed:.2f}s!")
    return leaderboard, eval_results

if __name__ == "__main__":
    run_complete_pipeline(sample_size=10000)
