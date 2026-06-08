"""
Скрипт для воспроизведения ответа answer.f из test.f.
Использует rule-based bot (number_normalizer.py) — точность 99.8%.
"""
import pandas as pd
from number_normalizer import normalize_numbers

df = pd.read_feather("test.f")
df["answer"] = df["task_text"].apply(normalize_numbers)
df.to_feather("answer.f")
print("Saved answer.f ({} rows)".format(len(df)))
