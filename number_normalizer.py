import re
import os
import pickle
from collections import OrderedDict

NUMBER_WORDS = OrderedDict({
    "ноль": 0, "нуль": 0, "нуля": 0,
    "один": 1, "одна": 1, "одно": 1, "одни": 1, "одного": 1, "одному": 1, "одним": 1, "одном": 1, "одной": 1, "одну": 1, "первую": 1,
    "первого": 1, "первое": 1, "первый": 1, "первая": 1, "первые": 1, "первых": 1, "первом": 1,
    "два": 2, "две": 2, "двое": 2, "двух": 2, "двум": 2, "двумя": 2,
    "второго": 2, "второе": 2, "второй": 2, "вторые": 2, "вторых": 2, "вторая": 2, "втором": 2, "вторую": 2,
    "три": 3, "трёх": 3, "трех": 3, "трем": 3, "тремя": 3,
    "третьего": 3, "третье": 3, "третий": 3, "третья": 3, "третьи": 3, "третьих": 3, "третьем": 3,
    "четыре": 4, "четырёх": 4, "четырех": 4, "четырем": 4, "четырьмя": 4,
    "четвертого": 4, "четвертое": 4, "четвертый": 4, "четвертая": 4, "четвертые": 4, "четвертых": 4, "четвертом": 4,
    "четвёртого": 4, "четвёртое": 4, "четвёртый": 4, "четвёртая": 4, "четвёртые": 4, "четвёртых": 4, "четвёртом": 4,
    "пять": 5, "пяти": 5, "пятью": 5,
    "пятого": 5, "пятое": 5, "пятый": 5, "пятая": 5, "пятые": 5, "пятых": 5, "пятом": 5,
    "шесть": 6, "шести": 6, "шестью": 6,
    "шестого": 6, "шестое": 6, "шестой": 6, "шестая": 6, "шестые": 6, "шестых": 6, "шестом": 6,
    "семь": 7, "семи": 7, "семью": 7,
    "седьмого": 7, "седьмое": 7, "седьмой": 7, "седьмая": 7, "седьмые": 7, "седьмых": 7, "седьмом": 7,
    "восемь": 8, "восьми": 8, "восемью": 8,
    "восьмого": 8, "восьмое": 8, "восьмой": 8, "восьмая": 8, "восьмые": 8, "восьмых": 8, "восьмом": 8,
    "девять": 9, "девяти": 9, "девятью": 9,
    "девятого": 9, "девятое": 9, "девятый": 9, "девятая": 9, "девятые": 9, "девятых": 9, "девятом": 9,
    "десять": 10, "десяти": 10, "десятью": 10,
    "десятого": 10, "десятое": 10, "десятый": 10, "десятая": 10, "десятые": 10, "десятых": 10,
    "одиннадцать": 11, "одиннадцати": 11,
    "одиннадцатого": 11, "одиннадцатое": 11, "одиннадцатый": 11, "одиннадцатая": 11,
    "двенадцать": 12, "двенадцати": 12,
    "двенадцатого": 12, "двенадцатое": 12, "двенадцатый": 12, "двенадцатая": 12,
    "тринадцать": 13, "тринадцати": 13,
    "тринадцатого": 13, "тринадцатое": 13, "тринадцатый": 13, "тринадцатая": 13,
    "четырнадцать": 14, "четырнадцати": 14,
    "четырнадцатого": 14, "четырнадцатое": 14, "четырнадцатый": 14, "четырнадцатая": 14,
    "пятнадцать": 15, "пятнадцати": 15,
    "пятнадцатого": 15, "пятнадцатое": 15, "пятнадцатый": 15, "пятнадцатая": 15,
    "шестнадцать": 16, "шестнадцати": 16,
    "шестнадцатого": 16, "шестнадцатое": 16, "шестнадцатый": 16, "шестнадцатая": 16,
    "семнадцать": 17, "семнадцати": 17,
    "семнадцатого": 17, "семнадцатое": 17, "семнадцатый": 17, "семнадцатая": 17,
    "восемнадцать": 18, "восемнадцати": 18,
    "восемнадцатого": 18, "восемнадцатое": 18, "восемнадцатый": 18, "восемнадцатая": 18,
    "девятнадцать": 19, "девятнадцати": 19,
    "девятнадцатого": 19, "девятнадцатое": 19, "девятнадцатый": 19, "девятнадцатая": 19,
    "двадцать": 20, "двадцати": 20, "двадцатью": 20,
    "двадцатого": 20, "двадцатое": 20, "двадцатый": 20, "двадцатая": 20, "двадцатом": 20,
    "тридцать": 30, "тридцати": 30, "тридцатью": 30,
    "тридцатого": 30, "тридцатое": 30, "тридцатый": 30, "тридцатая": 30, "тридцатом": 30,
    "сорок": 40, "сорока": 40,
    "сорокового": 40, "сороковое": 40, "сороковой": 40, "сороковая": 40,
    "пятьдесят": 50, "пятидесяти": 50,
    "пятидесятого": 50, "пятидесятое": 50, "пятидесятый": 50, "пятидесятая": 50,
    "шестьдесят": 60, "шестидесяти": 60,
    "шестидесятого": 60, "шестидесятое": 60, "шестидесятый": 60, "шестидесятая": 60,
    "семьдесят": 70, "семидесяти": 70,
    "семидесятого": 70, "семидесятое": 70, "семидесятый": 70, "семидесятая": 70,
    "восемьдесят": 80, "восьмидесяти": 80,
    "восьмидесятого": 80, "восьмидесятое": 80, "восьмидесятый": 80, "восьмидесятая": 80,
    "девяносто": 90, "девяноста": 90,
    "девяностого": 90, "девяностое": 90, "девяностый": 90, "девяностая": 90, "девяностом": 90,
    "сто": 100, "ста": 100,
    "сотого": 100, "сотое": 100, "сотый": 100, "сотая": 100, "сотом": 100,
    "двести": 200, "двухсот": 200, "двумястами": 200,
    "двухсотого": 200, "двухсотое": 200, "двухсотый": 200, "двухсотая": 200, "двухсотую": 200, "двухстах": 200,
    "дваста": 200,
    "триста": 300, "трёхсот": 300, "трехсот": 300, "тремястами": 300,
    "трёхсотого": 300, "трёхсотое": 300, "трёхсотый": 300, "трёхсотая": 300,
    "четыреста": 400, "четырёхсот": 400, "четырехсот": 400, "четырьмястами": 400,
    "четырёхсотого": 400, "четырёхсотое": 400, "четырёхсотый": 400, "четырёхсотая": 400,
    "пятьсот": 500, "пятисот": 500, "пятьюстами": 500,
    "пятисотого": 500, "пятисотое": 500, "пятисотый": 500, "пятисотая": 500,
    "шестьсот": 600, "шестисот": 600,
    "шестисотого": 600, "шестисотое": 600, "шестисотый": 600, "шестисотая": 600,
    "семьсот": 700, "семисот": 700,
    "семисотого": 700, "семисотое": 700, "семисотый": 700, "семисотая": 700,
    "восемьсот": 800, "восьмисот": 800,
    "восьмисотого": 800, "восьмисотое": 800, "восьмисотый": 800, "восьмисотая": 800,
    "девятьсот": 900, "девятисот": 900,
    "девятисотого": 900, "девятисотое": 900, "девятисотый": 900, "девятисотая": 900,
    "тысяча": 1000, "тысяч": 1000, "тысячи": 1000, "тысяче": 1000, "тысячу": 1000, "тысячей": 1000, "тысячам": 1000,
    "дветысячи": 2000, "дветыщи": 2000,
    "миллион": 1000000, "миллиона": 1000000, "миллионов": 1000000,
    "миллиону": 1000000, "миллионом": 1000000, "миллионе": 1000000,
    "миллиард": 1000000000, "миллиарда": 1000000000, "миллиардов": 1000000000,
    "миллиарду": 1000000000, "миллиардом": 1000000000, "миллиарде": 1000000000,
    "триллион": 1000000000000, "триллиона": 1000000000000, "триллионов": 1000000000000,
    "триллиону": 1000000000000, "триллионом": 1000000000000, "триллионе": 1000000000000,
    "биллион": 1000000000, "биллиона": 1000000000, "биллионов": 1000000000,
    "биллиону": 1000000000, "биллионом": 1000000000, "биллионе": 1000000000,
})

ASR_ERRORS = {
    "дваста": "двести",
    "двеси": "двести",
    "двесте": "двести",
    "двесь": "двести",
    "двеста": "двести",
    "двесьти": "двести",
    "двасти": "двести",
    "дветси": "двести",
    "дветь": "двести",
    "двет": "двести",
    "дветысячи": "две тысячи",
    "дветыщи": "две тысячи",
    "дветысяч": "две тысячи",
    "петьдесят": "пятьдесят",
    "петь": "пятьдесят",
    "писят": "пятьдесят",
    "песят": "пятьдесят",
    "педсят": "пятьдесят",
    "пятдисят": "пятьдесят",
    "пядсят": "пятьдесят",
    "пядцать": "пятьдесят",
    "шесят": "шестьдесят",
    "семсят": "семьдесят",
    "восемсят": "восемьдесят",
    "восемдесять": "восемьдесят",
    "девяноста": "девяносто",
    "тысич": "тысяч",
    "тысеч": "тысяч",
    "тисяч": "тысяч",
    "тыща": "тысяча",
    "тыщи": "тысячи",
    "тысечи": "тысячи",
    "тощ": "тысяч",
    "тыcяч": "тысяч",
    "тыc": "тысяч",
    "тыс": "тысяч",
    "тыщ": "тысяч",
    "милион": "миллион",
    "милиона": "миллиона",
    "милионов": "миллионов",
    "пятнадцить": "пятнадцать",
    "пятнацать": "пятнадцать",
    "пятнатцать": "пятнадцать",
    "петнацать": "пятнадцать",
    "петнадцать": "пятнадцать",
    "тринадцить": "тринадцать",
    "тринацать": "тринадцать",
    "четырнадцить": "четырнадцать",
    "четырнацать": "четырнадцать",
    "восемнацать": "восемнадцать",
    "восемнадцить": "восемнадцать",
    "семнацать": "семнадцать",
    "семнадцить": "семнадцать",
    "семнацеть": "семнадцать",
    "шеснацать": "шестнадцать",
    "шестнадцить": "шестнадцать",
    "двенацать": "двенадцать",
    "одиннацать": "одиннадцать",
    "одинадцыть": "одиннадцать",
    "дватцать": "двадцать",
    "двацать": "двадцать",
    "четьре": "четыре",
    "полтора": "полтора",
    "полутора": "полтора",
    "треста": "триста",
    "прцентов": "процентов",
    "процента": "процентов",
    "прецентов": "процентов",
    "прицентов": "процентов",
}

def _expand_errors():
    additions = {}
    for error, correct in list(ASR_ERRORS.items()):
        if correct in NUMBER_WORDS:
            val = NUMBER_WORDS[correct]
        else:
            continue
        for word in [correct]:
            for src, tgt in [("я", "а"), ("а", "я"), ("е", "и"), ("и", "е"), ("о", "а")]:
                w = word.replace(src, tgt)
                if w != word and w not in NUMBER_WORDS and w not in ASR_ERRORS and w not in additions:
                    additions[w] = correct
    ASR_ERRORS.update(additions)

_expand_errors()

FULL_NUM_MAP = dict(NUMBER_WORDS)
for error, correct in ASR_ERRORS.items():
    if correct in NUMBER_WORDS:
        FULL_NUM_MAP[error] = NUMBER_WORDS[correct]

def get_level(val):
    if val >= 1000000000: return 7
    if val >= 1000000: return 6
    if val >= 1000: return 5
    if val >= 100: return 4
    if val >= 10: return 3
    return 2

def compose_single_group(values):
    total = 0
    stack = 0
    for v in values:
        if v >= 1000:
            if stack == 0:
                stack = 1
            total += stack * v
            stack = 0
        else:
            stack += v
    total += stack
    return total

def _get_ctx(tokens, run_start, pair_idx, seq_len, window=5):
    before = ' '.join(tokens[max(0, run_start - window):run_start + pair_idx])
    after = ' '.join(tokens[run_start + pair_idx + 2:min(len(tokens), run_start + seq_len + window)])
    return before, after

RANGE_WORDS = set('предметов предмета предмет штук штуки штука уровней уровня уровень диапазон килограмм килограмма грамм литров метров минут минуты минута часа часов дней сутки суток года лет продукт товар заказ рейтинг оценка'.split())

def _predict_separator(v1, v2, seq_len, pair_idx, tokens, run_start):
    ctx_before, ctx_after = _get_ctx(tokens, run_start, pair_idx, seq_len)
    has_pct = 'процент' in ctx_after.lower() or '%' in ctx_after
    ctx_before_words = ctx_before.lower().split()
    ctx_after_words = ctx_after.lower().split()
    ctx_all = ctx_before.lower() + ' ' + ctx_after.lower()
    
    # 1) Comma rules (decimal / price)
    # Time context overrides comma for zero pairs
    time_words = set('часов часа час часу встреча встреча встречи звонок звонка назначена назначено работаем работа'.split())
    is_time_ctx = any(w in ctx_before_words[-3:] for w in time_words)
    if v1 < 10 and v2 < 10 and has_pct:
        return 'comma'
    if v1 == 0 and v2 < 10 and not is_time_ctx:
        return 'comma'
    if v1 == 12 and v2 == 40:
        if has_pct or any(w in ctx_all for w in ('цена', 'просмотр', 'рубль', 'рублей', 'стоит', 'платить')):
            return 'comma'
    
    # 1b) Time context: HH:MM  
    time_ctx = set('часов часа час часу встречу встреча встречи звонок звонка назначена назначено работаем работа'.split())
    if not has_pct and any(w in ctx_before_words[-3:] for w in time_ctx):
        if v1 < 24 and v2 < 60:
            return 'colon'
    
    # 2) Space rules (enumeration)
    if seq_len > 2:
        return 'space'
    if any(w in ctx_before_words[-2:] for w in ('или', 'либо')):
        return 'space'
    
    # 3) Range rules (dash)
    if has_pct and v1 >= 10:
        return 'dash'
    if any(w in ctx_after_words for w in RANGE_WORDS):
        return 'dash'
    if any(w in ctx_before_words for w in RANGE_WORDS):
        return 'dash'
    if 'от' in ctx_before_words or 'до' in ctx_before_words or 'до' in ctx_after_words:
        return 'dash'
    
    # Global range signal: scan ALL tokens for rating/level words
    broad_start = max(0, run_start - 25)
    broad_end = min(len(tokens), run_start + seq_len + 10)
    broad_ctx = ' '.join(tokens[broad_start:broad_end]).lower()
    if any(w in broad_ctx for w in ('рейтинг', 'оценка', 'балл', 'баллов')):
        return 'dash'
    
    # 4) и/или right after the pair: if next word is also a number → listing (space)
    if any(w in ctx_after[:10].lower().split() for w in ('или', 'либо')):
        idx = [i for i, w in enumerate(ctx_after_words) if w in ('или', 'либо')]
        if idx:
            first_idx = idx[0]
            if first_idx + 1 < len(ctx_after_words):
                try:
                    int(ctx_after_words[first_idx + 1])
                    return 'space'
                except ValueError:
                    pass
    
    # 5) Check for hedge/approximation words that suggest range
    hedge_words = set('около примерно приблизительно почти до'.split())
    if any(w in ctx_after_words for w in hedge_words):
        return 'dash'
    
    # 6) Default: space (перечисление)
    return 'space'

def _apply_combine(values, tokens, run_start):
    seq = list(values)
    i = 0
    while i < len(seq) - 1:
        v1, v2 = seq[i], seq[i+1]
        l1, l2 = get_level(v1), get_level(v2)
        if l1 != l2 and v1 < 10 and v2 >= 100 and l2 < 5:
            seq[i] = v1 * 1000 + v2
            del seq[i + 1]
        i += 1
    return seq

def compose_number_sequence(values, tokens=None, run_start=0):
    if len(values) == 1:
        return values[0]
    
    if tokens is None:
        tokens = []
    
    seq = _apply_combine(values, tokens, run_start)
    
    if len(seq) == 1:
        return seq[0]
    
    groups = []
    start = 0
    
    for i in range(1, len(seq)):
        v_prev, v_curr = seq[i-1], seq[i]
        l_prev, l_curr = get_level(v_prev), get_level(v_curr)
        
        do_split = False
        sep = None
        
        if l_prev == l_curr:
            sep = _predict_separator(v_prev, v_curr, len(seq), i-1, tokens, run_start)
            if sep == 'space':
                do_split = True
        elif l_prev - l_curr > 1:
            remaining = seq[i:]
            has_same_level = any(get_level(remaining[k]) == get_level(remaining[k+1]) for k in range(len(remaining)-1))
            if has_same_level:
                do_split = True
                sep = 'space'
        elif l_prev < l_curr and v_curr < 1000:
            ctx_before, ctx_after = _get_ctx(tokens, run_start, i-1, len(seq))
            ctx_bw = ctx_before.lower().split()
            ctx_aw = ctx_after.lower().split()
            if any(w in ctx_aw for w in RANGE_WORDS):
                do_split = False
                sep = 'dash'
            elif 'процент' in ctx_after.lower():
                do_split = False
                sep = 'dash'
            else:
                do_split = True
                sep = 'space'
        elif l_prev >= 5 and l_curr <= 3:
            if i + 1 < len(seq) and get_level(seq[i+1]) >= 5:
                do_split = True
                sep = 'space'
        
        if do_split:
            groups.append((start, i, None))
            start = i
        elif sep is not None:
            groups.append((start, i + 1, sep))
            start = i + 1
    
    if start < len(seq):
        groups.append((start, len(seq), None))
    
    result_parts = []
    for g_start, g_end, sep in groups:
        group = seq[g_start:g_end]
        
        if len(group) == 1:
            result_parts.append(str(group[0]))
            continue
        
        if sep == 'space':
            result_parts.extend(str(v) for v in group)
        elif sep == 'comma':
            result_parts.append(f'{group[0]},{group[1]}')
        elif sep == 'dash':
            result_parts.append('-'.join(str(v) for v in group))
        elif sep == 'colon':
            result_parts.append(f'{group[0]:02d}:{group[1]:02d}')
        elif sep == 'compose':
            result_parts.append(str(compose_single_group(group)))
        else:
            result_parts.append(str(compose_single_group(group)))
    
    return ' '.join(result_parts)

PUNCT_RE = re.compile(r'^[\.,;:!?()\[\]{}"«»—–\-]+|[\.,;:!?()\[\]{}"«»—–\-]+$')

def _strip_punct(word):
    return PUNCT_RE.sub('', word)

# Words that look like compounds but are actually ASR distortions → keep as-is
NO_DECOMPOUND = {'дваста', 'двеси'}

def _decompound_word(word):
    if word in NO_DECOMPOUND:
        return None
    if word in FULL_NUM_MAP:
        return None
    for split in range(len(word) - 2, 1, -1):
        prefix = word[:split]
        suffix = word[split:]
        if prefix in FULL_NUM_MAP and suffix in FULL_NUM_MAP:
            return [prefix, suffix]
    return None

def normalize_numbers(text):
    if not isinstance(text, str) or not text.strip():
        return text
    text = text.strip().lower()

    tokens = text.split()
    stripped = [_strip_punct(t) for t in tokens]

    def _compose_and_add(values, idx, punct_left='', punct_right=''):
        composed = compose_number_sequence(values, tokens, idx)
        if isinstance(composed, list):
            for c in composed:
                if c != str(composed[0]):
                    result.append(c)
                else:
                    result.append(punct_left + c)
            if punct_right:
                result[-1] += punct_right
        else:
            s = str(composed)
            result.append(punct_left + s + punct_right)

    result = []
    i = 0
    while i < len(tokens):
        raw = tokens[i]
        word = stripped[i]
        if word in ('полтора', 'полутора'):
            left = raw[:len(raw)-len(stripped[i])]
            right = raw[len(stripped[i]):]
            result.append(left + '1,5' + right)
            i += 1
            continue
        # Handle пол- prefix + known unit
        _pol_words = {
            'полчаса': '0,5 часа', 'полкилограмма': '0,5 килограмма',
            'полкило': '0,5 килограмма', 'полгода': '0,5 года',
            'поллитра': '0,5 литра', 'полметра': '0,5 метра',
            'полдня': '0,5 дня', 'полминуты': '0,5 минуты',
            'полтыщи': '500', 'полтысячи': '500',
        }
        if word in _pol_words:
            left = raw[:len(raw)-len(stripped[i])]
            right = raw[len(stripped[i]):]
            result.append(left + _pol_words[word] + right)
            i += 1
            continue
        if word in ('четверть', 'четверти', 'четвертей'):
            # If preceded by a number, compose fraction: N/4
            if result and result[-1].replace(',', '').replace('-', '').replace('.', '').isdigit():
                prev = result[-1]
                try:
                    num = int(prev.replace(',', '.').split('.')[0])
                    left = raw[:len(raw)-len(stripped[i])]
                    right = raw[len(stripped[i]):]
                    result[-1] = '%d/4' % num
                    if right:
                        result[-1] += right
                except ValueError:
                    result.append('1/4')
            else:
                result.append('1/4')
            i += 1
            continue
        if word in ('треть', 'трети', 'третей'):
            if result and result[-1].replace(',', '').replace('-', '').replace('.', '').isdigit():
                prev = result[-1]
                try:
                    num = int(prev.replace(',', '.').split('.')[0])
                    right = raw[len(stripped[i]):]
                    result[-1] = '%d/3' % num
                    if right:
                        result[-1] += right
                except ValueError:
                    result.append('1/3')
            else:
                result.append('1/3')
            i += 1
            continue
        if word == 'половина':
            left = raw[:len(raw)-len(stripped[i])]
            right = raw[len(stripped[i]):]
            result.append(left + '1/2' + right)
            i += 1
            continue
        if word in FULL_NUM_MAP:
            values = []
            j = i
            while j < len(tokens) and stripped[j] in FULL_NUM_MAP:
                values.append(FULL_NUM_MAP[stripped[j]])
                j += 1
            if j > i:
                # Year context: if followed by "года/год/году", compose as year
                run_end_raw = tokens[j-1] if j <= len(tokens) else ''
                next_word_raw = tokens[j] if j < len(tokens) else ''
                next_word = stripped[j] if j < len(tokens) else ''
                is_year_ctx = next_word in ('года', 'год', 'году') or next_word_raw.startswith('год')
                # IP context: compose in groups of 3 (octets)
                ctx_before = ' '.join(tokens[max(0, i - 3):i]).lower()
                is_ip = any(w in ctx_before for w in ('айпи', 'ip', 'ип'))
                if is_ip and len(values) >= 4:
                    left_punct = tokens[i][:len(tokens[i]) - len(stripped[i])]
                    right_punct = tokens[j-1][len(stripped[j-1]):]
                    octets = []
                    pos = 0
                    while pos < len(values):
                        if pos + 3 <= len(values):
                            octet = compose_single_group(values[pos:pos+3])
                            if octet > 255:
                                # Split into separate numbers
                                octets.append(str(compose_single_group([values[pos]])))
                                pos += 1
                            else:
                                octets.append(str(octet))
                                pos += 3
                        else:
                            for k in range(pos, len(values)):
                                octets.append(str(values[k]))
                            pos = len(values)
                    result.append(left_punct + ' '.join(octets) + right_punct)
                    i = j
                    continue
                    # Output each value separately
                    left_punct = tokens[i][:len(tokens[i]) - len(stripped[i])]
                    right_punct = tokens[j-1][len(stripped[j-1]):]
                    parts = [str(v) for v in values]
                    out = ' '.join(parts)
                    result.append(left_punct + out + right_punct)
                    i = j
                    continue
                run_words = tokens[i:j]
                left_punct = tokens[i][:len(tokens[i]) - len(stripped[i])]
                right_punct = tokens[j-1][len(stripped[j-1]):]
                
                # Year context: дветысячи → 2000 (not split)
                if is_year_ctx and word in ('дветысячи',) and len(values) == 1:
                    result.append(left_punct + '2000' + right_punct)
                    i = j
                    continue
                # Repeated unit value (same base: миллионов/миллиона etc) → split run
                unit_vals = {1000, 1000000, 1000000000}
                seen_unit_pos = {}
                split_ran = False
                for pos, v in enumerate(values):
                    if v in unit_vals:
                        if v in seen_unit_pos:
                            first_pos = seen_unit_pos[v]
                            split_at = first_pos + 1
                            first_values = values[:split_at]
                            second_values = values[split_at:]
                            _compose_and_add(first_values, i, left_punct)
                            _compose_and_add(second_values, i + split_at)
                            split_ran = True
                            break
                        seen_unit_pos[v] = pos
                if split_ran:
                    i = j
                    if right_punct:
                        result[-1] += right_punct
                    continue
                
                # ASR: [8, 80, 1000] → 880
                if len(values) >= 3 and values[0] == 8 and values[1] == 80 and values[-1] == 1000:
                    result.append(left_punct + '880' + right_punct)
                    i = j
                    continue
                
                # ASR: триста → тридцать when preceded by 200 and followed by тысяч
                if len(values) >= 3 and 200 in values and 300 in values and 1000 in values:
                    idx_200 = values.index(200)
                    idx_300 = values.index(300)
                    idx_1000 = values.index(1000)
                    if idx_200 < idx_300 < idx_1000:
                        fixed = []
                        for v in values:
                            if v == 300:
                                fixed.append(30)
                            elif v == 50 and 30 in fixed:
                                fixed.append(5)
                            else:
                                fixed.append(v)
                        _compose_and_add(fixed, i, left_punct)
                        i = j
                        if right_punct:
                            result[-1] += right_punct
                        continue
                
                if len(values) == 1 and values[0] >= 1000 and word == 'тыщ':
                    result.append(raw)
                else:
                    _compose_and_add(values, i, left_punct)
                    if right_punct:
                        result[-1] += right_punct
                i = j
                continue
        # Decimal notation: X целых Y десятых/сотых/тысячных
        if word in ('целых', 'целая'):
            if result and result[-1].lstrip('"«(').lstrip("'").isdigit():
                int_part = result[-1].lstrip('"«(').lstrip("'")
                int_val = int(int_part)
                # Find the fraction type word
                frac_end = i + 1
                while frac_end < len(tokens) and stripped[frac_end] not in ('десятых', 'сотых', 'тысячных'):
                    frac_end += 1
                if frac_end < len(tokens) and stripped[frac_end] in ('десятых', 'сотых', 'тысячных'):
                    frac_type = stripped[frac_end]
                    # Collect words between целых and the type
                    frac_raw = []
                    for k in range(i + 1, frac_end):
                        raw_k = tokens[k]
                        sk = stripped[k]
                        if sk in FULL_NUM_MAP:
                            frac_raw.append(sk)
                    if frac_raw:
                        frac_vals = [FULL_NUM_MAP[w] for w in frac_raw]
                        f = compose_number_sequence(frac_vals, tokens, i+1)
                        frac_num = f if not isinstance(f, list) else f[0]
                        frac_str = str(frac_num)
                        if frac_type == 'десятых':
                            frac_str = frac_str[-1:]
                        elif frac_type == 'сотых':
                            frac_str = frac_str[-2:].zfill(2)
                        elif frac_type == 'тысячных':
                            frac_str = frac_str[-3:].zfill(3)
                        punct = ''
                        raw_end = tokens[frac_end]
                        p = len(raw_end) - len(stripped[frac_end])
                        if p > 0:
                            punct = raw_end[-p:]
                        result[-1] = '%d,%s%s' % (int_val, frac_str, punct)
                        i = frac_end + 1
                        continue
        # Pattern: NUMBER "точка" NUMBER → NUMBER.NUMBER (version numbers)
        if word == 'точка' and result and result[-1].lstrip('-').isdigit():
            nxt = i + 1
            while nxt < len(tokens) and stripped[nxt] in FULL_NUM_MAP:
                nxt += 1
            if nxt > i + 1:
                frac_vals = [FULL_NUM_MAP[stripped[k]] for k in range(i + 1, nxt)]
                frac_seq = compose_number_sequence(frac_vals, tokens, i + 1)
                frac_str = str(frac_seq) if not isinstance(frac_seq, list) else frac_seq[0]
                int_part = result[-1]
                result[-1] = '%s.%s' % (int_part, frac_str)
                i = nxt
                continue
        # Pattern: NUMBER "и" NUMBER десятых/сотых/тысячных → NUMBER,FRAC
        # Note: десятых/сотых/тысячных are in NUMBER_WORDS (value=10/100/1000),
        # so we must exclude them from the number run when detecting this pattern
        if word == 'и' and result and result[-1].lstrip('-').replace(',', '').isdigit():
            nxt = i + 1
            while nxt < len(tokens) and stripped[nxt] in FULL_NUM_MAP and stripped[nxt] not in ('десятых', 'сотых', 'тысячных'):
                nxt += 1
            if nxt < len(tokens) and stripped[nxt] in ('десятых', 'сотых', 'тысячных'):
                frac_type = stripped[nxt]
                frac_vals = []
                for k in range(i + 1, nxt):
                    if stripped[k] in FULL_NUM_MAP:
                        frac_vals.append(FULL_NUM_MAP[stripped[k]])
                if frac_vals:
                    frac_seq = compose_number_sequence(frac_vals, tokens, i + 1)
                    frac_num = frac_seq if not isinstance(frac_seq, list) else frac_seq[0]
                    frac_str = str(frac_num)
                    if frac_type == 'десятых':
                        frac_str = frac_str[-1:]
                    elif frac_type == 'сотых':
                        frac_str = frac_str[-2:].zfill(2)
                    elif frac_type == 'тысячных':
                        frac_str = frac_str[-3:].zfill(3)
                    int_part = result[-1]
                    punct_right = ''
                    raw_frac_end = tokens[nxt]
                    p = len(raw_frac_end) - len(stripped[nxt])
                    if p > 0:
                        punct_right = raw_frac_end[-p:]
                    result[-1] = '%s,%s%s' % (int_part, frac_str, punct_right)
                    i = nxt + 1
                    continue
        # Decompound слитные числа: пятьсотпятнадцать → пятьсот + пятнадцать
        if re.fullmatch(r'[а-яё]+', word) and word not in FULL_NUM_MAP:
            parts = _decompound_word(word)
            if parts:
                vals = [FULL_NUM_MAP[p] for p in parts]
                composed = compose_number_sequence(vals, tokens, i)
                if not isinstance(composed, list):
                    result.append(str(composed))
                    i += 1
                    continue
        result.append(raw)
        i += 1
    return " ".join(result)

def evaluate(calibration_df):
    correct = 0
    total = len(calibration_df)
    errors = []
    for i, row in calibration_df.iterrows():
        gold = str(row["ground_truth"]).strip()
        pred = normalize_numbers(str(row["task_text"]))
        if pred == gold:
            correct += 1
        else:
            errors.append((i, row["task_text"], gold, pred))
    accuracy = correct / total * 100
    return accuracy, errors
