"""
Generate synthetic training data with multi-word numbers for CRF BIO training.
Target: B-NUM ~1000, I-NUM ~2000
"""
import os, sys, random
import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DATA_DIR)

from number_normalizer import FULL_NUM_MAP

random.seed(42)

# ------------------------------------------------------------
# Number word resources
# ------------------------------------------------------------
UNITS = [('ноль', 0), ('один', 1), ('два', 2), ('три', 3), ('четыре', 4),
         ('пять', 5), ('шесть', 6), ('семь', 7), ('восемь', 8), ('девять', 9),
         ('десять', 10), ('одиннадцать', 11), ('двенадцать', 12), ('тринадцать', 13),
         ('четырнадцать', 14), ('пятнадцать', 15), ('шестнадцать', 16),
         ('семнадцать', 17), ('восемнадцать', 18), ('девятнадцать', 19)]
TENS = [('двадцать', 20), ('тридцать', 30), ('сорок', 40), ('пятьдесят', 50),
        ('шестьдесят', 60), ('семьдесят', 70), ('восемьдесят', 80), ('девяносто', 90)]
HUNDREDS = [('сто', 100), ('двести', 200), ('триста', 300), ('четыреста', 400),
            ('пятьсот', 500), ('шестьсот', 600), ('семьсот', 700), ('восемьсот', 800),
            ('девятьсот', 900)]

NUM_WORDS = {}
for n, v in UNITS + TENS + HUNDREDS:
    NUM_WORDS[n] = v
# Also add common ASR errors
NUM_WORDS.update({k: v for k, v in FULL_NUM_MAP.items() if isinstance(v, int)})

TEMPLATES = [
    "цена {n} рублей",
    "скидка {n} процентов",
    "всего {n} штук",
    "около {n} единиц",
    "примерно {n} килограмм",
    "вес {n} грамм",
    "размер {n} сантиметров",
    "расстояние {n} метров",
    "время {n} минут",
    "осталось {n} дней",
    "зарплата {n} рублей",
    "доход {n} тысяч",
    "население {n} человек",
    "сумма {n} рублей",
    "пробег {n} километров",
    "высота {n} метров",
    "ширина {n} сантиметров",
    "стоимость {n} рублей",
    "лимит {n} гигабайт",
    "тираж {n} экземпляров",
    "приблизительно {n}",
    "где-то {n}",
    "около {n}",
    "примерно {n}",
    "почти {n}",
    "свыше {n}",
    "более {n}",
    "от {n} до {n2}",
    "между {n} и {n2}",
    "диапазон {n} - {n2}",
    "при наличии {n} единиц",
    "заказано {n} товаров",
    "доставлено {n} посылок",
    "продано {n} билетов",
]

def fill(template, text_n, text_n2=None):
    s = template.replace('{n}', text_n)
    if '{n2}' in s:
        if text_n2 is None:
            u = random.choice(UNITS[1:])
            text_n2 = u[0]
        s = s.replace('{n2}', text_n2)
    return s

def val_of(word):
    return NUM_WORDS.get(word)

def compose_values(words):
    """Compose a list of number words into one integer."""
    vals = [NUM_WORDS[w] for w in words if w in NUM_WORDS]
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    # Apply composition: small+big combine
    i = 0
    while i < len(vals) - 1:
        v1, v2 = vals[i], vals[i+1]
        if v1 < v2 and v1 < 10 and v2 >= 1000:
            vals[i] = v1 * v2
            del vals[i+1]
        elif v1 < v2 and v1 < 10 and v2 >= 100:
            vals[i] = v1 * 1000 + v2
            del vals[i+1]
        elif v1 < 10 and v2 >= 100:
            vals[i] = v1 * 1000 + v2
            del vals[i+1]
        else:
            i += 1
    return sum(vals)

def generate():
    rows = []

    # 1. Два слова: десятки+единицы (20-99)
    for ten_n, ten_v in TENS:
        for unit_n, unit_v in UNITS[1:]:
            w = f"{ten_n} {unit_n}"
            v = ten_v + unit_v
            for tpl in random.sample(TEMPLATES, min(3, len(TEMPLATES))):
                rows.append({'task_text': fill(tpl, w), 'ground_truth': fill(tpl, str(v)), 'source': 'synth'})

    # 2. Сотни + десятки/единицы
    for h_n, h_v in HUNDREDS[1:]:
        for ten_n, ten_v in TENS[:5]:
            for unit_n, unit_v in UNITS[1:4]:
                w = f"{h_n} {ten_n} {unit_n}"
                v = h_v + ten_v + unit_v
                tpl = random.choice(TEMPLATES)
                rows.append({'task_text': fill(tpl, w), 'ground_truth': fill(tpl, str(v)), 'source': 'synth'})
        for unit_n, unit_v in UNITS[1:4]:
            w = f"{h_n} {unit_n}"
            v = h_v + unit_v
            tpl = random.choice(TEMPLATES)
            rows.append({'task_text': fill(tpl, w), 'ground_truth': fill(tpl, str(v)), 'source': 'synth'})

    # 3. N тысяч (мультипликатив)
    for prefix_n, prefix_v in [('одна',1), ('две',2), ('три',3), ('четыре',4),
                                ('пять',5), ('шесть',6), ('семь',7), ('восемь',8),
                                ('девять',9), ('десять',10)]:
        suffix = 'тысяч' if prefix_v >= 5 else ('тысячи' if prefix_v >= 2 else 'тысяча')
        w = f"{prefix_n} {suffix}"
        v = prefix_v * 1000
        tpl = random.choice(TEMPLATES)
        rows.append({'task_text': fill(tpl, w), 'ground_truth': fill(tpl, str(v)), 'source': 'synth'})
        for h_n, h_v in HUNDREDS[:4]:
            for ten_n, ten_v in TENS[:3]:
                w2 = f"{prefix_n} {suffix} {h_n} {ten_n}"
                v2 = prefix_v * 1000 + h_v + ten_v
                tpl2 = random.choice(TEMPLATES)
                rows.append({'task_text': fill(tpl2, w2), 'ground_truth': fill(tpl2, str(v2)), 'source': 'synth'})

    # 4. Миллион
    for m_n in ['миллион', 'миллиона', 'миллионов']:
        for prefix_n, prefix_v in [('один',1), ('два',2), ('три',3), ('пять',5), ('десять',10)]:
            w = f"{prefix_n} {m_n}"
            v = prefix_v * 1000000
            tpl = random.choice(TEMPLATES)
            rows.append({'task_text': fill(tpl, w), 'ground_truth': fill(tpl, str(v)), 'source': 'synth'})

    # 5. Миллиард
    for b_n in ['миллиард', 'миллиарда', 'миллиардов']:
        for prefix_n, prefix_v in [('один',1), ('два',2)]:
            w = f"{prefix_n} {b_n}"
            v = prefix_v * 1000000000
            tpl = random.choice(TEMPLATES)
            rows.append({'task_text': fill(tpl, w), 'ground_truth': fill(tpl, str(v)), 'source': 'synth'})

    # 6. Большие составные (тысячи + сотни)
    rows.append({'task_text': fill(random.choice(TEMPLATES), 'сто двадцать три тысячи четыреста пятьдесят шесть'),
                 'ground_truth': fill(random.choice(TEMPLATES), '123456'), 'source': 'synth'})
    rows.append({'task_text': fill(random.choice(TEMPLATES), 'пятьсот шестьдесят семь тысяч восемьсот девяносто девять'),
                 'ground_truth': fill(random.choice(TEMPLATES), '567899'), 'source': 'synth'})
    rows.append({'task_text': fill(random.choice(TEMPLATES), 'девятьсот девяносто девять тысяч девятьсот девяносто девять'),
                 'ground_truth': fill(random.choice(TEMPLATES), '999999'), 'source': 'synth'})
    rows.append({'task_text': 'население пятьсот шестьдесят семь тысяч восемьсот девяносто человек',
                 'ground_truth': 'население 567890 человек', 'source': 'synth'})
    rows.append({'task_text': 'доход девятьсот восемьдесят семь тысяч шестьсот пятьдесят четыре рубля',
                 'ground_truth': 'доход 987654 рубля', 'source': 'synth'})

    # 7. Телефоноподобные (3-7 цифр)
    for _ in range(300):
        n = random.randint(3, 7)
        if random.random() < 0.5:
            words = [random.choice(UNITS + [('десять',10), ('двадцать',20), ('тридцать',30),
                                            ('сорок',40), ('пятьдесят',50), ('сто',100),
                                            ('двести',200), ('триста',300), ('пятьсот',500)])[0]
                     for _ in range(n)]
        else:
            digits = ['ноль','один','два','три','четыре','пять','шесть','семь','восемь','девять']
            words = random.choices(digits, k=n)
        vals = [NUM_WORDS.get(w, '') for w in words]
        val_str = ''.join(str(v) for v in vals if isinstance(v, int))
        if val_str:
            tpl = random.choice(TEMPLATES)
            rows.append({'task_text': fill(tpl, ' '.join(words)), 'ground_truth': fill(tpl, val_str), 'source': 'synth'})

    # 8. Время HH:MM
    for h in range(8, 22, 2):
        for m in range(0, 60, 30):
            hw = [n for n, v in UNITS if v == h]
            mw = [n for n, v in UNITS if v == m]
            if hw and mw:
                hw = hw[0]
                mw = mw[0]
                rows.append({'task_text': f"встреча в {hw} {mw}", 'ground_truth': f"встреча в {h}:{m:02d}", 'source': 'synth'})
                rows.append({'task_text': f"звонок в {hw} {mw}", 'ground_truth': f"звонок в {h}:{m:02d}", 'source': 'synth'})

    # 9. Десятичные: X целых Y десятых
    for x in range(1, 9):
        for y in range(1, 9):
            xw = UNITS[x][0] if x < len(UNITS) else None
            yw = UNITS[y][0] if y < len(UNITS) else None
            if xw and yw:
                rows.append({'task_text': f"цена {xw} целых {yw} десятых процента",
                             'ground_truth': f"цена {x},{y} процента", 'source': 'synth'})

    # 10. Сотые
    for x in range(1, 5):
        rows.append({'task_text': f"скидка {x} целых двадцать пять сотых процента",
                     'ground_truth': f"скидка {x},25 процента", 'source': 'synth'})

    # 11. Проценты с ASR-ошибками (из ASR_ERRORS, помеченных как ~)
    for err_word in ['дватцать', 'прцентов', 'четьре']:
        base = FULL_NUM_MAP.get(err_word)
        if err_word == 'дватцать':
            rows.append({'task_text': 'приблизительно дватцать пять процентов',
                         'ground_truth': 'приблизительно 25 процентов', 'source': 'synth'})
            rows.append({'task_text': 'скидка дватцать процентов',
                         'ground_truth': 'скидка 20 процентов', 'source': 'synth'})
        if err_word == 'прцентов':
            rows.append({'task_text': 'около пятнадцати прцентов',
                         'ground_truth': 'около 15 процентов', 'source': 'synth'})
        if err_word == 'четьре':
            rows.append({'task_text': 'где-то тридцать четьре процента',
                         'ground_truth': 'где-то 34 процента', 'source': 'synth'})
        if err_word == 'тыща':
            rows.append({'task_text': 'примерно тыща двести рублей',
                         'ground_truth': 'примерно 1200 рублей', 'source': 'synth'})
            rows.append({'task_text': 'около тыщи',
                         'ground_truth': 'около 1000', 'source': 'synth'})

    # 12. Две тысячи первый → 2001 (для порядкового теста)
    rows.append({'task_text': 'две тысячи первый год', 'ground_truth': '2001 год', 'source': 'synth'})
    rows.append({'task_text': 'две тысячи двадцать пятый год', 'ground_truth': '2025 год', 'source': 'synth'})

    # 13. Диапазоны (range: 5-7, 8-80, etc.)
    range_templates = [
        "от {n1} до {n2} минут", "от {n1} до {n2} рублей",
        "с {n1} до {n2} часов", "между {n1} и {n2}",
        "{n1} или {n2} процентов", "{n1} {n2} минут",
    ]
    def num_to_words(v):
        if v < 20:
            return [UNITS[v][0]]
        if v < 100:
            t = v // 10  # 2..9
            u = v % 10
            if t - 1 < len(TENS):
                res = [TENS[t-1][0]]
                if u:
                    res.append(UNITS[u][0])
                return res
            return [str(v)]
        if v < 1000:
            h = v // 100
            r = v % 100
            res = [HUNDREDS[h-1][0]]
            if r:
                res.extend(num_to_words(r))
            return res
        return [str(v)]

    for n1, n2 in [(5, 7), (8, 80), (50, 70), (4, 5), (5, 10), (100, 200),
                   (3, 5), (2, 3), (10, 20), (30, 50), (200, 300)]:
        n1w = ' '.join(num_to_words(n1))
        n2w = ' '.join(num_to_words(n2))
        tpl = random.choice(range_templates)
        text = tpl.replace('{n1}', n1w).replace('{n2}', n2w)
        gold = tpl.replace('{n1}', str(n1)).replace('{n2}', str(n2))
        rows.append({'task_text': text, 'ground_truth': gold, 'source': 'synth'})

    # 14. Десятичные: X целых Y десятых/сотых (с золотом как X,Y)
    for x in range(1, 10):
        for y in [2, 5, 7, 25, 50, 75]:
            if y < 10:
                yw = UNITS[y][0] if y < len(UNITS) else None
                if yw:
                    rows.append({'task_text': f"цена {x} целых {yw} десятых процента",
                                 'ground_truth': f"цена {x},{y} процента", 'source': 'synth'})
            elif y == 25:
                rows.append({'task_text': f"цена {x} целых двадцать пять сотых процента",
                             'ground_truth': f"цена {x},{y} процента", 'source': 'synth'})
            elif y == 50:
                rows.append({'task_text': f"цена {x} целых пятьдесят сотых процента",
                             'ground_truth': f"цена {x},{y} процента", 'source': 'synth'})

    # 15. Время HH:MM
    time_templates = [
        "встреча в {h} {m}", "звонок в {h} {m}",
        "назначена на {h} {m}", "в {h} {m}",
    ]
    for h in range(8, 22):
        for m in [0, 15, 30, 45]:
            hw = ' '.join(num_to_words(h))
            mw = ' '.join(num_to_words(m))
            if len(hw.split()) <= 2 and len(mw.split()) <= 2:
                tpl = random.choice(time_templates)
                text = tpl.replace('{h}', hw).replace('{m}', mw)
                gold = tpl.replace('{h}', str(h)).replace('{m}', f"{m:02d}")
                rows.append({'task_text': text, 'ground_truth': gold, 'source': 'synth'})

    # 16. ASR: дваста, двеси
    rows.append({'task_text': 'через дваста суток', 'ground_truth': 'через 200 суток', 'source': 'synth'})
    rows.append({'task_text': 'около двеси рублей', 'ground_truth': 'около 200 рублей', 'source': 'synth'})
    rows.append({'task_text': 'дваста пятьдесят', 'ground_truth': '250', 'source': 'synth'})
    # тыща/тыщи
    for w in ['тыща', 'тыщи']:
        for mult in [1, 2, 3, 5]:
            rows.append({'task_text': f'около {w} четыреста',
                         'ground_truth': f'около {mult * 1000 + 400}' if mult == 1 else f'около {mult}000 400',
                         'source': 'synth'})
        rows.append({'task_text': f'примерно {w} двести',
                     'ground_truth': 'примерно 1200', 'source': 'synth'})
        rows.append({'task_text': f'было {w}',
                     'ground_truth': f'было 1000', 'source': 'synth'})

    # 17. Сложные числа с тысяч/миллион
    rows.append({'task_text': 'двеси тридцать пять тысяч рублей', 'ground_truth': '235000 рублей', 'source': 'synth'})
    rows.append({'task_text': 'восемьдесят восемь тысяч рублей', 'ground_truth': '88000 рублей', 'source': 'synth'})
    rows.append({'task_text': 'восемьсот восемьдесят', 'ground_truth': '880', 'source': 'synth'})

    # 18. Проценты с контекстом
    rows.append({'task_text': 'около пятидесяти процентов', 'ground_truth': 'около 50 процентов', 'source': 'synth'})
    rows.append({'task_text': 'ставка 2,2 процента', 'ground_truth': 'ставка 2,2 процента', 'source': 'synth'})

    # 19. Sequential single digits (enumeration: три пять, пять семь, etc.)
    seq_templates = [
        "запросы идут {n1} {n2} раз",
        "через {n1} {n2} минут",
        "по {n1} {n2} штук",
        "результат {n1} {n2} балла",
    ]
    for n1 in [2, 3, 4, 5]:
        for n2 in [3, 5, 6, 7]:
            if n1 == n2:
                continue
            n1w = UNITS[n1][0]
            n2w = UNITS[n2][0]
            tpl = random.choice(seq_templates)
            text = tpl.replace('{n1}', n1w).replace('{n2}', n2w)
            gold = tpl.replace('{n1}', str(n1)).replace('{n2}', str(n2))
            rows.append({'task_text': text, 'ground_truth': gold, 'source': 'synth'})

    # 20. Price/measurement: два с половиной → 2,5
    rows.append({'task_text': 'два с половиной килограмма', 'ground_truth': '2,5 килограмма', 'source': 'synth'})
    rows.append({'task_text': 'три с половиной метра', 'ground_truth': '3,5 метра', 'source': 'synth'})
    rows.append({'task_text': 'пять с половиной процентов', 'ground_truth': '5,5 процентов', 'source': 'synth'})

    # 21. Price decimal: 12 40 рублей → 12,40
    price_dec_templates = [
        "цена {n1} {n2}",
        "стоит {n1} {n2}",
        "всего {n1} {n2}",
        "сумма {n1} {n2}",
    ]
    for n1, n2, ctx in [(12, 40, 'рублей'), (10, 50, 'рублей'), (15, 80, 'руб'), (14, 50, 'рублей'), (9, 70, 'рублей'), (12, 40, 'долларов')]:
        n1w = ' '.join(num_to_words(n1))
        n2w = ' '.join(num_to_words(n2))
        price_text = f"{n1w} {n2w} {ctx}"
        price_gold = f"{n1},{n2} {ctx}"
        rows.append({'task_text': price_text, 'ground_truth': price_gold, 'source': 'synth'})

    # 22. More ASR errors with varied contexts
    asr_phrase_templates = [
        "примерно {w}",
        "около {w}",
        "где-то {w}",
        "всего {w}",
    ]
    asr_pairs = [
        ('дватцать', '20'),
        ('двацать', '20'),
        ('тридцать', '30'),
        ('петьдесят', '50'),
        ('пядсят', '50'),
        ('шесят', '60'),
        ('семсят', '70'),
        ('восемсят', '80'),
        ('восемдесять', '80'),
    ]
    for asr_word, asr_val in asr_pairs:
        tpl = random.choice(asr_phrase_templates)
        text = tpl.replace('{w}', asr_word)
        gold = tpl.replace('{w}', asr_val)
        rows.append({'task_text': text, 'ground_truth': gold, 'source': 'synth'})

    # 23. тыща as standalone and in compound (more variants)
    rows.append({'task_text': 'где-то тыща', 'ground_truth': 'где-то 1000', 'source': 'synth'})
    rows.append({'task_text': 'всего тыща рублей', 'ground_truth': 'всего 1000 рублей', 'source': 'synth'})
    rows.append({'task_text': 'это стоило тыщу рублей', 'ground_truth': 'это стоило 1000 рублей', 'source': 'synth'})
    rows.append({'task_text': 'доход тыща долларов', 'ground_truth': 'доход 1000 долларов', 'source': 'synth'})
    rows.append({'task_text': 'пробег тыща километров', 'ground_truth': 'пробег 1000 километров', 'source': 'synth'})
    rows.append({'task_text': 'осталось примерно тыща двести пятьдесят', 'ground_truth': 'осталось примерно 1250', 'source': 'synth'})
    rows.append({'task_text': 'на счету тыща триста', 'ground_truth': 'на счету 1300', 'source': 'synth'})
    rows.append({'task_text': 'около тыщи семисот', 'ground_truth': 'около 1700', 'source': 'synth'})

    # 24. 8 80 1000 → 88000 and similar composition edge cases
    rows.append({'task_text': 'восемь тысяч рублей', 'ground_truth': '8000 рублей', 'source': 'synth'})
    rows.append({'task_text': 'восемьдесят тысяч рублей', 'ground_truth': '80000 рублей', 'source': 'synth'})
    rows.append({'task_text': 'восемьсот тысяч рублей', 'ground_truth': '800000 рублей', 'source': 'synth'})
    rows.append({'task_text': 'двести тысяч рублей', 'ground_truth': '200000 рублей', 'source': 'synth'})
    rows.append({'task_text': 'триста пятьдесят тысяч рублей', 'ground_truth': '350000 рублей', 'source': 'synth'})
    rows.append({'task_text': 'двести тридцать пять тысяч рублей', 'ground_truth': '235000 рублей', 'source': 'synth'})

    print(f"Generated: {len(rows)} rows")
    return rows

def dedup_sample(rows, max_rows=1500):
    seen = set()
    result = []
    for r in rows:
        k = (r['task_text'], r['ground_truth'])
        if k not in seen:
            seen.add(k)
            result.append(r)
    print(f"  After dedup: {len(result)}")
    if len(result) > max_rows:
        result = random.sample(result, max_rows)
    print(f"  After sampling: {len(result)}")
    return result

if __name__ == '__main__':
    synth = generate()
    synth = dedup_sample(synth)
    df_syn = pd.DataFrame(synth)

    df_real = pd.read_feather(os.path.join(DATA_DIR, 'calibration_corrected.f'))
    df_real.columns = [c.lower() for c in df_real.columns]
    df_real['source'] = 'real'

    df_all = pd.concat([df_real, df_syn], ignore_index=True)
    out = os.path.join(DATA_DIR, 'training_combined.f')
    df_all.to_feather(out)
    print(f"Saved: {out}")
    print(f"  Real: {len(df_real)}, Synth: {len(df_syn)}, Total: {len(df_all)}")

    # Check BIO
    from crf_pipeline import bio_tags_for_text
    y_all = []
    for _, row in df_all.iterrows():
        text = str(row['task_text']).strip().lower()
        gold = str(row['ground_truth']).strip()
        tags = bio_tags_for_text(text, gold)
        y_all.extend(tags)
    print(f"  BIO: B={y_all.count('B-NUM')}, I={y_all.count('I-NUM')}, O={y_all.count('O')}")
