import pandas as pd

df = pd.read_csv("/Users/jiri/Code/ABM/health-taste-belief/data/finaldf.csv")

df['ed'] = df['ed'].map({1: 'low', 2: 'mid', 3: 'high'})
df['geslacht'] = df['geslacht'].map({1: 'male', 2: 'female'})

ed_order = ['low', 'mid', 'high']

# Gender count across ed
print("=== Gender count by education ===")
gender_count = df.groupby(['ed', 'geslacht']).size().unstack().reindex(ed_order)
gender_count['total'] = gender_count.sum(axis=1)
gender_count.loc['total'] = gender_count.sum(axis=0)
print(gender_count)
print()

# M (SD) by education
cols = ['leeftijd', 'height', 'weight', 'BMI', 'veg_int', 'fruit_int', 'volkorn_int', 'ht']

print("=== n by education ===")
n_by_ed = df.groupby('ed').size().reindex(ed_order).rename('n')
n_by_ed.loc['total'] = n_by_ed.sum()
print(n_by_ed)
print()

df['health_score'] = (df['veg_int'] + df['fruit_int'] + df['volkorn_int']) / 3.0
df['health_score_5'] = (df['veg_int'] + df['fruit_int'] + df['volkorn_int'] + df['fish_int'] + (7 - df['meat_int'])) / 5.0

print("=== M (SD) by education ===")
groups = ed_order + ['total']
for col in cols + ['health_score', 'health_score_5']:
    row = []
    for level in groups:
        sub = df[col] if level == 'total' else df.loc[df['ed'] == level, col]
        row.append(f"{sub.mean():.2f} ({sub.std():.2f})")
    print(f"{col:15s}  " + "  |  ".join(f"{groups[i]:>5}: {row[i]}" for i in range(len(groups))))
