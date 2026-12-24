"""Порівняння двох локальних моделей на однакових завданнях."""
from pathlib import Path
from time import perf_counter
import ollama

root = Path(__file__).resolve().parent
models = ['gemma3:4b', 'qwen2.5vl:3b']
opts = dict(temperature=0, num_predict=350, num_ctx=4096)
questions = [
    'Поясни українською двома реченнями, що таке MFA.',
    'Наведи приклад її використання студентом. Назви два різні фактори.',
    'Напиши українською рівно три короткі поради про захист пошти, по одній у рядку.',
    'Вкажи кількість невдалих входів за кожен день з графіка, день максимуму та загальну суму. Відповідай українською.'
]


def run(model):
    history, results = [], []
    path = root / (model.replace(':', '_') + '.txt')
    with path.open('w', encoding='utf8') as out:
        print(model, file=out)
        for i, prompt in enumerate(questions):
            print(model, i+1, flush=True)
            start = perf_counter()
            if i == 2:
                text = ollama.generate(model=model, prompt=prompt, options=opts).response
            else:
                message = dict(role='user', content=prompt)
                if i == 3:
                    history = []
                    message['images'] = [str(root / 'logins.png')]
                history.append(message)
                text = ollama.chat(model=model, messages=history, options=opts).message.content
                history.append(dict(role='assistant', content=text))
            elapsed = perf_counter() - start
            results.append((elapsed, text.strip()))
            print(f'\n{prompt}\n{text}\nЧас: {elapsed:.2f} с', file=out, flush=True)
    return results


if __name__ == '__main__':
    a, b = map(run, models)
    with (root/'comparison.txt').open('w', encoding='utf8') as f:
        print(*models, file=f)
        for label, x, y in zip(['Чат','Контекст','Генерація','Графік'], a, b):
            print(f'{label}: {x[0]:.2f} / {y[0]:.2f} с, {len(x[1])} / {len(y[1])} символів', file=f)
        times = [sum(t for t,_ in result) for result in (a,b)]
        print('Швидша за сумою часу:', models[times.index(min(times))],
              'Різниця, с:', round(abs(times[0]-times[1]),2), file=f)
        print('Час включає можливе завантаження моделі. Один прогін.', file=f)
        for model, result in zip(models, (a,b)):
            print(model, 'Непорожніх рядків у генерації (ціль 3):',
                  sum(bool(s.strip()) for s in result[2][1].splitlines()), file=f)
            import re
            nums = set(re.findall(r'\b\d+\b',result[3][1]))
            print('Знайдено очікуваних чисел на графіку:',len(nums & {'12','30','18','60'}),'/4', file=f)
        print('Перевірити вручну: різні фактори MFA, зв’язність діалогу, зміст порад, Mon 12, Tue 30 (максимум), Wed 18, разом 60.',file=f)
