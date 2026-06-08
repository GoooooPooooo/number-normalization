"""
CRF-based number normalizer with BIO tagging.
Trains CRF, evaluates vs rule-based bot, tests on new sentences.
"""
import os, sys, re, pickle
import numpy as np
import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DATA_DIR)

from number_normalizer import _strip_punct, FULL_NUM_MAP, NUMBER_WORDS, ASR_ERRORS, normalize_numbers

# ------------------------------------------------------------
# BIO tagging helpers
# ------------------------------------------------------------
B, I, O = 'B-NUM', 'I-NUM', 'O'

# Words that are in FULL_NUM_MAP but should NOT be tagged as number tokens
# (fraction indicators, not proper numbers)
FRAC_WORDS = {'десятых', 'десятая', 'десятое', 'десятые', 'десятый',
              'сотых', 'сотая', 'сотое', 'сотые', 'сотый',
              'тысячных', 'тысячная', 'тысячное', 'тысячные', 'тысячный',
              'половина', 'половины', 'половиной', 'половину',
              'треть', 'трети', 'третей',
              'четверть', 'четверти', 'четвертей'}

def _expand_gold_tokens(gold):
    """Split punctuated gold tokens for BIO alignment.
    '14:30' -> '14 30', '5-7' -> '5 7', '12,40' -> '12 40'.
    Returns expanded gold string where each digit group is a separate token.
    """
    return re.sub(r'(\d+)[:\-,](\d+)', r'\1 \2', gold)

def bio_tags_for_text(text, gold):
    """Align text tokens with gold and produce BIO labels.
    Detects multi-token numbers by checking if consecutive FULL_NUM_MAP tokens
    in text correspond to a single digit token in gold.
    """
    from number_normalizer import _decompound_word

    tokens = text.strip().lower().split()
    # Expand gold punctuation so 14:30 -> 14 30, 5-7 -> 5 7
    gold_expanded = _expand_gold_tokens(gold.strip().lower())
    gold_tokens = gold_expanded.split()
    tags = [O] * len(tokens)
    ti, gi = 0, 0
    while ti < len(tokens) and gi < len(gold_tokens):
        tw = _strip_punct(tokens[ti])
        gw = _strip_punct(gold_tokens[gi])
        gw_is_digit = gw.lstrip('-').replace(',', '').replace('.', '').replace('/', '').isdigit()
        if tw in FULL_NUM_MAP and gw_is_digit:
            # This is a number: check if it's multi-token
            # Count consecutive FULL_NUM_MAP tokens from ti
            num_run = []
            ri = ti
            while ri < len(tokens):
                rw = _strip_punct(tokens[ri])
                if rw in FULL_NUM_MAP:
                    num_run.append(rw)
                    ri += 1
                else:
                    break
            # Exclude fraction words from the number run
            num_run_clean = [w for w in num_run if w not in FRAC_WORDS]
            if len(num_run_clean) == 1:
                tags[ti] = B
                ti += 1
                gi += 1
            elif len(num_run_clean) > 1:
                # How many gold digit tokens are left in this gold run?
                gold_digit_run = 0
                rgi = gi
                while rgi < len(gold_tokens):
                    rgw = _strip_punct(gold_tokens[rgi])
                    if rgw.lstrip('-').replace(',', '').replace('.', '').replace('/', '').isdigit():
                        gold_digit_run += 1
                        rgi += 1
                    else:
                        break
                # Use the minimum of text tokens and gold digit tokens
                num_to_tag = max(len(num_run_clean), max(gold_digit_run, 1)) if gold_digit_run <= 1 else min(len(num_run_clean), gold_digit_run)
                tags[ti] = B
                ti += 1
                for _ in range(num_to_tag - 1):
                    if ti < len(tokens) and _strip_punct(tokens[ti]) not in FRAC_WORDS:
                        tags[ti] = I
                        ti += 1
                    else:
                        break
                # Advance gold past all consumed digit tokens
                if gold_digit_run > 0:
                    gi += gold_digit_run
                else:
                    gi += 1
            else:
                tags[ti] = O
                ti += 1
                gi += 1
        elif tw in FULL_NUM_MAP:
            tags[ti] = O  # number word but gold has text
            ti += 1
            gi += 1
        else:
            tags[ti] = O
            ti += 1
            if not gw_is_digit:
                gi += 1
    return tags


def compose_from_bio(tokens, bio_tags):
    """Given tokens and BIO tags, compose multi-token B/I runs into composed numbers.
    Converts words to values via FULL_NUM_MAP, then calls compose_number_sequence.
    """
    from number_normalizer import compose_number_sequence, _decompound_word

    result = []
    i = 0
    while i < len(tokens):
        if bio_tags[i] == B:
            # Start of a number: collect all consecutive I tokens
            group_indices = [i]
            i += 1
            while i < len(tokens):
                nxt = _strip_punct(tokens[i])
                if bio_tags[i] == I or (bio_tags[i] == O and nxt in FULL_NUM_MAP and nxt not in FRAC_WORDS):
                    group_indices.append(i)
                    i += 1
                else:
                    break
            # Convert words to values
            values = []
            punct = ''
            for gi in group_indices:
                w = _strip_punct(tokens[gi])
                punct = tokens[gi][:len(tokens[gi]) - len(w)]
                if w in FULL_NUM_MAP:
                    values.append(FULL_NUM_MAP[w])
                else:
                    decomp = _decompound_word(w)
                    if decomp is not None:
                        for dw in decomp:
                            if dw in FULL_NUM_MAP:
                                values.append(FULL_NUM_MAP[dw])
                            else:
                                values = None
                                break
                        if values is None:
                            break
                    else:
                        values = None
                        break
            if values and len(values) == 1:
                result.append(punct + str(values[0]))
            elif values:
                composed = compose_number_sequence(values, tokens, group_indices[0])
                if composed is not None:
                    result.append(punct + str(composed))
                else:
                    for v in values:
                        result.append(punct + str(v))
            else:
                for gi in group_indices:
                    result.append(tokens[gi])
        elif bio_tags[i] in (I, O):
            result.append(tokens[i])
            i += 1
        else:
            result.append(tokens[i])
            i += 1

    # Post-processing: join adjacent digit groups with separator
    TIME_CTX = {'встреча', 'встречи', 'встречу', 'звонок', 'звонка',
                'назначена', 'назначено', 'работаем'}
    RANGE_CTX = {'или', 'либо', 'от', 'до', 'между', 'свыше'}
    # Find adjacent digit pairs and join
    i = 0
    while i < len(result) - 1:
        # Check if both are pure digit strings (from compose)
        cur_digit = result[i].lstrip('-').replace('.','').isdigit() and any(c.isdigit() for c in result[i])
        nxt_digit = result[i+1].lstrip('-').replace('.','').isdigit() and any(c.isdigit() for c in result[i+1])
        if cur_digit and nxt_digit:
            # Find original tokens context around these positions
            ctx_words = set()
            for ti in range(max(0, i - 3), min(len(result), i + 4)):
                ctx_words.add(result[ti].lower())
            # Decimal: before процент/процента or after целых
            pct_ctx = any('процент' in w or w == '%' for w in ctx_words)
            # Time: before встреча/часов etc.
            time_ctx = any(w in TIME_CTX for w in ctx_words)
            # Range: или, от, до context
            range_ctx = any(w in RANGE_CTX for w in ctx_words)
            # Colon candidate: 0-23 and 0-59
            is_time_pair = False
            try:
                v1 = int(result[i].replace(',', '.').split('.')[0])
                v2 = int(result[i+1].replace(',', '.').split('.')[0])
                if 0 <= v1 <= 23 and 0 <= v2 <= 59:
                    is_time_pair = True
            except:
                pass

            sep = ' '
            if pct_ctx and not range_ctx:
                sep = ','
            elif time_ctx and is_time_pair:
                sep = ':'
            elif range_ctx:
                sep = '-'
            elif is_time_pair:
                sep = ':'
            result[i] = result[i] + sep
            del result[i+1]
        i += 1
    return ' '.join(result)


def greedy_bio_expand(tokens, bio_tags):
    """Convert sparse BIO (only B-NUM on first token) to full BIO by greedily
    tagging all following FULL_NUM_MAP tokens as I-NUM.
    """
    new_tags = list(bio_tags)
    i = 0
    while i < len(new_tags):
        if new_tags[i] == B:
            i += 1
            while i < len(new_tags):
                nxt = _strip_punct(tokens[i])
                if nxt in FULL_NUM_MAP:
                    new_tags[i] = I
                    i += 1
                else:
                    break
        else:
            i += 1
    return new_tags

# ------------------------------------------------------------
# Feature extraction for CRF (per-token)
# ------------------------------------------------------------
def word2features(tokens, pos):
    tw = tokens[pos]
    stripped = _strip_punct(tw)
    feats = {
        'bias': 1.0,
        'word.lower()': tw.lower(),
        'word.isdigit()': tw.lstrip('-').replace('.','').isdigit(),
        'word.stripped()': stripped,
        'word.len()': len(stripped),
        'word.is_punct': int(stripped != tw),
        'word.in_number_words': int(stripped in NUMBER_WORDS),
        'word.in_full_map': int(stripped in FULL_NUM_MAP),
        'word.in_asr_errors': int(stripped in ASR_ERRORS),
    }
    for c in stripped[:6].ljust(6, '#'):
        feats[f'word.char({c})'] = 1
    for n in [2, 3]:
        s = stripped[:6].ljust(6, '#')
        for i in range(6 - n + 1):
            gram = s[i:i+n]
            if '#' not in gram:
                feats[f'word.ngram({n})({gram})'] = 1
    for offset in [-2, -1, 1, 2]:
        idx = pos + offset
        if 0 <= idx < len(tokens):
            ctx = _strip_punct(tokens[idx])
            feats[f'ctx({offset}).lower()'] = tokens[idx].lower()
            feats[f'ctx({offset}).stripped'] = ctx
            feats[f'ctx({offset}).in_map'] = int(ctx in FULL_NUM_MAP)
            feats[f'ctx({offset}).len'] = len(ctx)
        else:
            feats[f'ctx({offset})'] = 'BOS' if offset < 0 else 'EOS'
    return feats


def sent2features(tokens):
    return [word2features(tokens, pos) for pos in range(len(tokens))]


# ------------------------------------------------------------
# Load data and prepare
# ------------------------------------------------------------
print("Loading data...")
combined_path = os.path.join(DATA_DIR, 'training_combined.f')
if os.path.exists(combined_path):
    df = pd.read_feather(combined_path)
    print(f"  Loaded combined data: {len(df)} rows")
else:
    df = pd.read_feather(os.path.join(DATA_DIR, 'calibration_corrected.f'))
    print(f"  Loaded calibration data: {len(df)} rows")
df.columns = [c.lower() for c in df.columns]

print("Creating BIO labels...")
X_all = []
y_all = []
sentences_text = []
for idx, row in df.iterrows():
    text = str(row['task_text']).strip().lower()
    gold = str(row['ground_truth']).strip()
    tokens = text.split()
    tags = bio_tags_for_text(text, gold)
    # Only keep sentences with at least some tokens
    if len(tokens) == 0:
        continue
    X_all.append(sent2features(tokens))
    y_all.append(tags)
    sentences_text.append(text)

print(f"  Sentences: {len(X_all)}")
print(f"  Tags: {[t for taglist in y_all for t in taglist].count(B)} B, "
      f"{[t for taglist in y_all for t in taglist].count(I)} I, "
      f"{[t for taglist in y_all for t in taglist].count(O)} O")

# Train/val split
from sklearn.model_selection import train_test_split
indices = list(range(len(X_all)))
train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42)

X_train = [X_all[i] for i in train_idx]
y_train = [y_all[i] for i in train_idx]
X_val = [X_all[i] for i in val_idx]
y_val = [y_all[i] for i in val_idx]

print(f"  Train: {len(X_train)}, Val: {len(X_val)}")

# ------------------------------------------------------------
# Train CRF
# ------------------------------------------------------------
import sklearn_crfsuite

print("\nTraining CRF...")
crf = sklearn_crfsuite.CRF(
    algorithm='lbfgs',
    c1=0.1,
    c2=0.1,
    max_iterations=200,
    all_possible_transitions=True,
    verbose=False
)
crf.fit(X_train, y_train)

# Evaluate on validation set
y_pred = crf.predict(X_val)

from sklearn_crfsuite import metrics
print(f"\nValidation metrics:")
print(metrics.flat_classification_report(y_val, y_pred, labels=[B, I, O], digits=3))

# ------------------------------------------------------------
# Full evaluation on real calibration data only (pipeline)
# ------------------------------------------------------------
print("\n=== Full pipeline evaluation (real data only) ===")

# Load real calibration data for evaluation
real_path = os.path.join(DATA_DIR, 'calibration_corrected.f')
df_real = pd.read_feather(real_path)
df_real.columns = [c.lower() for c in df_real.columns]

# Rule-based bot baseline
from number_normalizer import normalize_numbers
bot_errors = 0
for idx, row in df_real.iterrows():
    text = str(row['task_text']).strip()
    gold = str(row['ground_truth']).strip()
    bot = normalize_numbers(text)
    if bot.strip().lower() != gold.strip().lower():
        bot_errors += 1
bot_acc = 100 * (1 - bot_errors / len(df_real))
print(f"  Rule-based bot:  {bot_acc:.1f}% ({bot_errors} errors)")

# CRF pipeline
crf_preds = []
for idx, row in df_real.iterrows():
    text = str(row['task_text']).strip().lower()
    tokens = text.split()
    feats = sent2features(tokens)
    tags = crf.predict([feats])[0]
    composed = compose_from_bio(tokens, tags)
    crf_preds.append(composed)

crf_errors = 0
for idx, row in df_real.iterrows():
    gold = str(row['ground_truth']).strip().lower()
    if crf_preds[idx].strip().lower() != gold:
        crf_errors += 1
crf_acc = 100 * (1 - crf_errors / len(df_real))
print(f"  CRF:             {crf_acc:.1f}% ({crf_errors} errors)")

# Show CRF errors
if crf_errors > 0:
    print(f"\nCRF errors ({crf_errors}):")
    for idx, row in df_real.iterrows():
        gold = str(row['ground_truth']).strip().lower()
        pred = crf_preds[idx]
        if pred.strip().lower() != gold:
            text = str(row['task_text']).strip()
            print(f"    [{idx}] IN:  {text}")
            print(f"          GOLD: {gold}")
            print(f"          CRF:  {pred}")

# ------------------------------------------------------------
# Test on new sentences
# ------------------------------------------------------------
print("\n\n=== CRF Inference on new sentences ===\n")

test_sentences = [
    ("1.1", "цена составляет две целых пять десятых процента"),
    ("1.2", "скидка одна целая двадцать пять сотых процента"),
    ("1.3", "комиссия полтора процента от суммы"),
    ("2.1", "сто двадцать три тысячи четыреста пятьдесят шесть рублей"),
    ("2.2", "девятьсот девяносто девять тысяч девятьсот девяносто девять"),
    ("2.3", "миллион двести тридцать четыре тысячи"),
    ("3.1", "на третьем месте в выдаче"),
    ("3.2", "пятый по счёту клиент"),
    ("3.3", "десятилетие компании"),
    ("4.1", "встреча в четырнадцать тридцать"),
    ("4.2", "работаем с девяти до восемнадцати"),
    ("4.3", "через полтора часа"),
    ("5.1", "размер один метр двадцать на восемьдесят сантиметров"),
    ("5.2", "вес два килограмма триста грамм"),
    ("5.3", "объём пятьсот миллилитров"),
    ("6.1", "мой номер восемь девятьсот шестьдесят пять"),
    ("6.2", "код региона семьдесят семь"),
    ("6.3", "добавочный номер двести сорок пять"),
    ("7.1", "приблезительно дватцать пять процентов"),
    ("7.2", "около пятнадцати прцентов"),
    ("7.3", "где то тридцать четьре процента"),
    ("8.1", "примерно тыща двести рублеи"),
    ("8.2", "около пятисот руб"),
    ("8.3", "где то триста сорок пять"),
    ("9.1", "примено двадцать три штуки"),
    ("9.2", "где то пятнадцать едениц"),
    ("9.3", "около семидесяти восьми"),
    ("10.1", "от ста до двухсот пятидесяти рублей"),
    ("10.2", "пятьдесят семь процентов роста за три месяца"),
    ("10.3", "двадцать первый век"),
    ("11.1", "десять миллионов просмотров"),
    ("11.2", "сто миллиардов рублей оборот"),
    ("11.3", "пятьсот тысяч пользователей"),
    ("12.1", "номер квартиры сто двенадцать"),
    ("12.2", "этаж седьмой"),
    ("12.3", "подъезд третий"),
    ("13.1", "полкилограмма"),
    ("13.2", "четверть часа"),
    ("13.3", "три четверти от суммы"),
    ("14.1", "двадцать пять целых пять десятых процента"),
    ("14.2", "ноль целых пять десятых процента"),
    ("14.3", "сто пятьдесят процентов"),
    ("15.1", "примерно двести"),
    ("15.2", "около тысячи"),
    ("15.3", "где то пятьдесят шесть"),
]

results_lines = []
results_lines.append("# CRF BIO Inference Results")
results_lines.append("")

for sid, text in test_sentences:
    tokens = text.strip().lower().split()
    feats = sent2features(tokens)
    tags = crf.predict([feats])[0]
    composed = compose_from_bio(tokens, tags)
    bot = normalize_numbers(text)
    tag_str = ', '.join(f"{t}:{tag}" for t, tag in zip(tokens, tags) if tag != 'O')
    results_lines.append(f"**{sid}** INPUT: `{text}`")
    if tag_str:
        results_lines.append(f"  BIO: `{tag_str}`")
    results_lines.append(f"  CRF: `{composed}`")
    results_lines.append(f"  BOT: `{bot}`")
    results_lines.append("")

out_path = os.path.join(DATA_DIR, 'crf_inference_results.md')
with open(out_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(results_lines))
print(f"Сохранено: {out_path}")

# Print to console
for line in results_lines:
    print(line)

# Save CRF model
model_path = os.path.join(DATA_DIR, 'crf_model.pkl')
with open(model_path, 'wb') as f:
    pickle.dump(crf, f)
print(f"CRF model saved: {model_path}")
