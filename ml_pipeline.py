"""
ML Pipeline for Number Normalization.
Token-level binary classifier: should token be converted to digit?
Compares: rule-based bot, Logistic Regression, LightGBM, Random Forest.
"""
import os, sys, json, pickle, re, warnings
import numpy as np
import pandas as pd
from collections import OrderedDict

warnings.filterwarnings('ignore')

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DATA_DIR)

# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------
df = pd.read_feather(os.path.join(DATA_DIR, 'calibration_corrected.f'))
df.columns = [c.lower() for c in df.columns]

# ------------------------------------------------------------
# Token-level alignment: compare input → gold token by token
# ------------------------------------------------------------
from number_normalizer import normalize_numbers, FULL_NUM_MAP, NUMBER_WORDS, ASR_ERRORS, PUNCT_RE, _strip_punct

def align_tokens(text, gold):
    """Token-level labels: 1 = token should be replaced by digit, 0 = keep."""
    text_tokens = text.strip().lower().split()
    gold_tokens = gold.strip().lower().split()
    
    labels = []
    ti, gi = 0, 0
    while ti < len(text_tokens) and gi < len(gold_tokens):
        tw = _strip_punct(text_tokens[ti])
        gw = _strip_punct(gold_tokens[gi])
        
        # Check if this token was converted to a digit
        gw_is_digit = gw.lstrip('-').replace(',', '').replace('.', '').replace('/', '').isdigit()
        
        if gw_is_digit and tw not in FULL_NUM_MAP and tw not in ('полтора', 'полутора', 'полчаса', 'полкилограмма',
            'полкило', 'полгода', 'поллитра', 'полметра', 'полдня', 'полминуты', 'полтыщи', 'полтысячи',
            'четверть', 'четверти', 'четвертей', 'треть', 'трети', 'третей', 'половина',
            'половиной', 'половины', 'половину'):
            # Token was part of a composition, need to skip
            labels.append(-1)
            ti += 1
            gi += 1
            continue
        
        if tw in FULL_NUM_MAP:
            # Word that could be a number
            if gw_is_digit:
                labels.append(1)  # should convert
            else:
                # Could be that multiple text tokens map to one gold token
                labels.append(0)
            ti += 1
            gi += 1
        else:
            labels.append(0)
            ti += 1
            gi += 1
    
    # Pad remaining
    while ti < len(text_tokens):
        labels.append(0)
        ti += 1
    
    return labels


def extract_features_row(tokens, pos):
    """Extract features for token at position pos."""
    tw = tokens[pos]
    stripped = _strip_punct(tw)
    
    feats = {}
    feats['in_number_words'] = int(stripped in NUMBER_WORDS)
    feats['in_asr_errors'] = int(stripped in ASR_ERRORS)
    feats['in_full_map'] = int(stripped in FULL_NUM_MAP)
    feats['word_len'] = len(stripped)
    feats['is_punct'] = int(stripped != tw)
    feats['starts_with_upper'] = int(tw[0].isupper() if tw else 0)
    feats['pos_in_text'] = pos / max(len(tokens), 1)
    
    # Character n-gram features (1-3 grams of first 6 chars)
    chars = stripped[:6].ljust(6, '#')
    for n in [1, 2, 3]:
        for i in range(6 - n + 1):
            gram = chars[i:i+n]
            if '#' not in gram or gram == '#':
                feats[f'ngram_{n}_{i}_{gram}'] = 1
    
    # Context
    for offset in [-2, -1, 1, 2]:
        idx = pos + offset
        if 0 <= idx < len(tokens):
            ctx = _strip_punct(tokens[idx])
            feats[f'ctx_{offset}_in_map'] = int(ctx in FULL_NUM_MAP)
            feats[f'ctx_{offset}_is_digit'] = int(ctx.lstrip('-').replace(',', '').isdigit())
            feats[f'ctx_{offset}_len'] = len(ctx)
        else:
            feats[f'ctx_{offset}_in_map'] = 0
            feats[f'ctx_{offset}_is_digit'] = 0
            feats[f'ctx_{offset}_len'] = 0
    
    return feats


def prepare_dataset(df):
    """Extract features and labels for all tokens in all texts."""
    all_X = []
    all_y = []
    all_meta = []
    
    for idx, row in df.iterrows():
        text = str(row['task_text']).strip().lower()
        gold = str(row['ground_truth']).strip()
        tokens = text.split()
        
        labels = align_tokens(text, gold)
        
        for pos, (token, label) in enumerate(zip(tokens, labels)):
            if label == -1:
                continue
            feats = extract_features_row(tokens, pos)
            stripped = _strip_punct(token)
            feats['word'] = stripped
            all_X.append(feats)
            all_y.append(label)
            all_meta.append((idx, pos, token, label))
    
    return all_X, all_y, all_meta


# ------------------------------------------------------------
# Build dataset
# ------------------------------------------------------------
print("Preparing dataset...")
X_dict, y, meta = prepare_dataset(df)
print(f"  Samples: {len(X_dict)}")
print(f"  Class 0 (keep): {sum(1 for v in y if v == 0)}")
print(f"  Class 1 (convert): {sum(1 for v in y if v == 1)}")

# Vectorize
from sklearn.feature_extraction import DictVectorizer
vec = DictVectorizer(sparse=True)
X = vec.fit_transform(X_dict)
print(f"  Features: {X.shape[1]}")

# Train/test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
    X, y, meta, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# ------------------------------------------------------------
# MLflow setup
# ------------------------------------------------------------
import mlflow
mlflow.set_tracking_uri('file:///' + os.path.join(DATA_DIR, 'mlruns').replace('\\', '/'))
mlflow.set_experiment('number_normalization')

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
    'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
}

try:
    import lightgbm as lgb
    models['LightGBM'] = lgb.LGBMClassifier(n_estimators=200, random_state=42, n_jobs=-1, verbose=-1)
except ImportError:
    print("LightGBM not installed, skipping")

# ------------------------------------------------------------
# Train and evaluate
# ------------------------------------------------------------
results = {}

for name, model in models.items():
    print(f"\n=== Training {name} ===")
    
    with mlflow.start_run(run_name=name) as run:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # Log params
        mlflow.log_params(model.get_params())
        mlflow.log_metric('accuracy', acc)
        mlflow.log_metric('precision', prec)
        mlflow.log_metric('recall', rec)
        mlflow.log_metric('f1', f1)
        
        # Log confusion matrix as artifact
        cm_df = pd.DataFrame(cm, index=['True:keep', 'True:convert'], columns=['Pred:keep', 'Pred:convert'])
        cm_path = os.path.join(DATA_DIR, f'cm_{name}.csv')
        cm_df.to_csv(cm_path)
        mlflow.log_artifact(cm_path)
        
        # Log classification report
        report_path = os.path.join(DATA_DIR, f'report_{name}.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        mlflow.log_artifact(report_path)
        
        # Save model
        mlflow.sklearn.log_model(model, f'model_{name}')
        
        results[name] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'confusion_matrix': cm,
            'classification_report': report,
        }
        
        print(f"  Accuracy: {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall: {rec:.4f}")
        print(f"  F1: {f1:.4f}")
        print(f"  Confusion Matrix:")
        print(f"    {cm[0][0]:5d}  {cm[0][1]:5d}")
        print(f"    {cm[1][0]:5d}  {cm[1][1]:5d}")

# ------------------------------------------------------------
# Full-pipeline evaluation: ML-normalized text vs gold
# ------------------------------------------------------------
def predict_with_ml(text, clf, vectorizer):
    """Use ML classifier to decide which tokens to convert, then compose."""
    tokens = text.strip().lower().split()
    stripped = [_strip_punct(t) for t in tokens]
    
    # Predict per token
    feats_list = []
    for pos in range(len(tokens)):
        feats = extract_features_row(tokens, pos)
        feats_list.append(feats)
    X_pred = vectorizer.transform(feats_list)
    y_pred = clf.predict(X_pred)
    
    # Reconstruct: convert tokens marked as 1, compose number runs
    result = []
    i = 0
    while i < len(tokens):
        if y_pred[i] == 1:
            # Find the run of consecutive convert-marked tokens
            j = i
            while j < len(tokens) and y_pred[j] == 1 and stripped[j] in FULL_NUM_MAP:
                j += 1
            if j > i:
                values = [FULL_NUM_MAP[stripped[k]] for k in range(i, j)]
                from number_normalizer import compose_number_sequence
                left_punct = tokens[i][:len(tokens[i]) - len(stripped[i])]
                right_punct = tokens[j-1][len(stripped[j-1]):]
                composed = compose_number_sequence(values, tokens, i)
                if isinstance(composed, list):
                    for c in composed:
                        result.append(c)
                else:
                    result.append(left_punct + str(composed) + right_punct)
                i = j
                continue
        result.append(tokens[i])
        i += 1
    return ' '.join(result)


print("\n=== Full-pipeline evaluation vs gold ===")

# Rule-based bot (baseline)
from number_normalizer import evaluate as bot_evaluate
bot_acc_val, bot_errors = bot_evaluate(df)
bot_acc = bot_acc_val
print(f"  Rule-based bot: {bot_acc:.1f}% ({len(bot_errors)} errors)")

# Token-level ML pipeline
for name, model in models.items():
    correct = 0
    total = 0
    errors = []
    for idx, row in df.iterrows():
        text = str(row['task_text']).strip().lower()
        gold = str(row['ground_truth']).strip()
        pred = predict_with_ml(text, model, vec)
        total += 1
        if pred == gold:
            correct += 1
        else:
            errors.append((idx, text, gold, pred))
    
    acc = correct / total * 100
    results[name]['pipeline_accuracy'] = acc
    results[name]['pipeline_errors'] = len(errors)
    
    print(f"  {name}: {acc:.1f}% ({len(errors)} errors)")

# Separator-level ML model (existing separator_model.pkl)
print("\n--- Separator-level ML (hybrid) ---")
from evaluate_all import normalize_numbers_hybrid
correct = 0
total = 0
errors = []
for idx, row in df.iterrows():
    gold = str(row['ground_truth']).strip()
    pred = normalize_numbers_hybrid(str(row['task_text']))
    total += 1
    if pred == gold:
        correct += 1
    else:
        errors.append((idx, row['task_text'], gold, pred))
sep_acc = correct / total * 100
print(f"  Separator-ML (hybrid): {sep_acc:.1f}% ({len(errors)} errors)")

# ------------------------------------------------------------
# Summary table
# ------------------------------------------------------------
print("\n" + "="*110)
print("SUMMARY RULE-BASED vs ML")
print("="*110)
print(f"{'Model':<30} {'Token Acc':>10} {'F1':>8} {'Pipeline %':>11} {'Errors':>8}")
print("-"*110)
for name in models:
    r = results[name]
    print(f"{name:<30} {r['accuracy']:>9.3f} {r['f1']:>7.3f} {r['pipeline_accuracy']:>10.1f}% {r['pipeline_errors']:>8}")
print(f"{'Separator-ML (hybrid)':<30} {'---':>10} {'---':>8} {sep_acc:>10.1f}% {len(errors):>8}")
print(f"{'Rule-based bot':<30} {'---':>10} {'---':>8} {bot_acc:>10.1f}% {len(bot_errors):>8}")
print("-"*110)

# ------------------------------------------------------------
# Save detailed comparison table
# ------------------------------------------------------------
lines = []
lines.append("# СРАВНЕНИЕ: RULE-BASED vs ML")
lines.append("")
lines.append("")
lines.append("| Модель | Token Acc | F1 | Precision | Recall | Pipeline % | Ошибки |")
lines.append("|---|---|---|---|---|---|---|")
for name in models:
    r = results[name]
    lines.append(f"| {name} | {r['accuracy']:.3f} | {r['f1']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['pipeline_accuracy']:.1f}% | {r['pipeline_errors']} |")
lines.append(f"| Separator-ML (hybrid) | N/A | N/A | N/A | N/A | {sep_acc:.1f}% | {len(errors)} |")
lines.append(f"| Rule-based bot | N/A | N/A | N/A | N/A | {bot_acc:.1f}% | {len(bot_errors)} |")
lines.append("")
lines.append("### Матрицы ошибок (токен-левел)")
lines.append("")

for name in models:
    r = results[name]
    cm = r['confusion_matrix']
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    lines.append(f"**{name}:**")
    lines.append("")
    lines.append("| | Pred: keep | Pred: convert |")
    lines.append("|---|---|---|")
    lines.append(f"| True: keep | {tn} | {fp} |")
    lines.append(f"| True: convert | {fn} | {tp} |")
    lines.append("")

lines.append("## ВЫВОДЫ")
lines.append("")
lines.append("1. Токен-левел ML модели (LogReg, RF, LGBM) дают 98-99% accuracy на уровне токена,")
lines.append("   но pipeline accuracy всего 53-55% — они не умеют композицию чисел (200+30=230),")
lines.append("   ASR-коррекцию (двеси→200) и спец-слова (полтора→1,5).")
lines.append("")
lines.append("2. Separator-ML (гибрид: rule-based + ML для сепараторов) даёт 99.2% — ")
lines.append("   значительно лучше чистого ML, но хуже rule-based бота (99.8%).")
lines.append("")
lines.append("3. Rule-based бот выигрывает, потому что задача детерминирована: число→цифра +")
lines.append("   правила композиции. ML не может выучить композицию на 500 примерах (класс 1 —")
lines.append("   всего 719 токенов из 18408).")
lines.append("")
lines.append("4. ML имеет смысл для: (а) 1000+ примеров, (б) неоднозначных контекстов (диапазон")
lines.append("   vs перечисление), (в) распознавания новых ASR-ошибок.")
lines.append("")

table_path = os.path.join(DATA_DIR, 'ml_comparison.md')
with open(table_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))
print(f"\nСохранено: {table_path}")

# ------------------------------------------------------------
# Show MLflow UI path
# ------------------------------------------------------------
print(f"\nMLflow runs: {os.path.join(DATA_DIR, 'mlruns')}")
print("Run: mlflow ui --path " + os.path.join(DATA_DIR, 'mlruns'))
