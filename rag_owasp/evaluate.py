"""Порівняння пошуку та калібрування на восьми запитах."""
import config
from step2_chunk import load_documents
from step3_index import build_index
from step4_retrieve import Retriever, best_similarity
from step5_generate import answer

cases = [
    ('Як безпечно зберігати паролі?', 'password-storage'),
    ('Які атрибути встановити для сесійних cookie?', 'session-management'),
    ('Як запобігти SQL-ін’єкціям?', 'sql-injection'),
    ('Як перевіряти тип завантаженого файла?', 'file-upload'),
    ('Які події слід журналювати?', 'logging'),
]
outside = ['Як зварити борщ?', 'Де розташований Стокгольм?', 'Яка маса Місяця?']


def main():
    base = config.COLLECTION
    with open('evaluation.txt', 'w', encoding='utf8') as out:
        def log(*args):
            print(*args, file=out, flush=True)

        for size in (500, 3000, 1500):
            config.CHUNK_SIZE = size
            config.COLLECTION = base if size == 1500 else f'{base}_exp_{size}'
            chunks = load_documents()
            if size != 1500:
                assert_count = build_index(chunks)
                if assert_count != len(chunks):
                    raise RuntimeError('Неповний індекс')
            r = Retriever()
            if r.collection.count() != len(chunks):
                raise RuntimeError('Перебудуйте основний індекс з CHUNK_SIZE=1500')
            log('Розмір', size, 'фрагментів', len(chunks))
            scores, ranks = [], []
            for question, target in cases:
                hits = r.search(question)
                docs = [h['metadata']['doc'] for h in hits]
                rank = docs.index(target)+1 if target in docs else 0
                ranks.append(rank)
                scores.append(best_similarity(hits))
                log(question, scores[-1], docs, 'Позиція цільового документа:', rank or 'немає')
            log('Top-1:', ranks.count(1), '/5. Top-K:', sum(bool(n) for n in ranks), '/5')
        negatives = []
        for q in outside:
            negatives.append(best_similarity(r.search(q)))
            log(q, negatives[-1])
        if max(negatives) < min(scores):
            threshold = (max(negatives)+min(scores))/2
            (config.DATA_DIR/'threshold.txt').write_text(str(threshold), encoding='utf8')
            log('Збережений поріг:', threshold)
            config.MIN_SIMILARITY = threshold
        else:
            log('Групи перетинаються. Потрібна ручна перевірка. Поточний поріг:', config.MIN_SIMILARITY)
        result = answer(cases[0][0], r)
        log(result['answer'], result['warnings'])
        for source in result['sources']:
            log(source, result['hits'][source['n']-1]['text'])


if __name__ == '__main__':
    main()
