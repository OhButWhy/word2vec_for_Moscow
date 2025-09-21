import argparse
from pathlib import Path

from gensim.models import Word2Vec

BASE_DIR = Path(__file__).parent
SENTS_FILE = BASE_DIR / "wiki_sentences_lemmas.txt"
MODEL_FILE = BASE_DIR / "wiki_w2v.model"

def sentence_iter(path: Path):
    """Построчно читает файл с предложениями и возвращает токены по строкам.

    Каждая строка файла должна содержать токены, разделённые пробелами.
    Пустые строки пропускаются.
    """
    with path.open(encoding="utf-8") as f:
        for line in f:
            toks = line.strip().split()
            if toks:
                yield toks


def train_if_needed(force=False):
    """Загружает готовую модель или обучает новую при необходимости.

    Аргументы:
        force (bool): если True — переобучить модель даже если файл модели
            уже существует.

    Возвращает:
        gensim.models.Word2Vec: загруженная или заново обученная модель.
    """
    if MODEL_FILE.exists() and not force:
        return Word2Vec.load(str(MODEL_FILE))
    if not SENTS_FILE.exists():
        raise FileNotFoundError(f"Нет файла {SENTS_FILE}")
    sentences = list(sentence_iter(SENTS_FILE))
    print(f"Обучение: предложений={len(sentences)}")
    model = Word2Vec(
        sentences=sentences,
        vector_size=200,
        window=5,
        min_count=5,
        sg=1,
        negative=10,
        epochs=20,
        workers=4,
        seed=42
    )
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_FILE))
    print(f"Сохранено: {MODEL_FILE}")
    return model


def nearest(model: Word2Vec, word: str, topn=1):
    """Печатает список ближайших слов к заданному слову.

    Если слова нет в словаре модели, подсказывает несколько кандидатов
    по первой букве.
    """
    w = word.lower()
    if w not in model.wv:
        print(f"[!] '{word}' нет в словаре")
        cand = [t for t in model.wv.index_to_key if t.startswith(w[:1])][:8]
        if cand:
            print("Возможные варианты:", ", ".join(cand))
        return
    res = model.wv.most_similar(w, topn=topn)
    print(f"Ближайшее к '{word}': {res}")


def interactive(model: Word2Vec):
    """Простой интерактивный цикл: принимает слово и печатает ближайшие."""
    print("Введите слово (Enter для выхода). Пример: москва")
    while True:
        try:
            w = input("> ").strip()
        except EOFError:
            break
        if not w:
            break
        nearest(model, w, topn=1)


def parse_args():
    """Разбирает аргументы командной строки."""
    p = argparse.ArgumentParser(description="Поиск ближайшего слова (Word2Vec)")
    p.add_argument("--word", "-w", help="Слово для поиска (если не указано — интерактивный режим)")
    p.add_argument("--retrain", action="store_true", help="Переобучить модель заново")
    return p.parse_args()


def main():
    """Точка входа: подготавливает модель и запускает выбранный режим."""
    args = parse_args()
    model = train_if_needed(force=args.retrain)
    if args.word:
        nearest(model, args.word, topn=1)
    else:
        # демонстрация по заданию
        print("Демонстрация (задание):")
        nearest(model, "москва", topn=1)
        print()
        interactive(model)

if __name__ == "__main__":
    main()