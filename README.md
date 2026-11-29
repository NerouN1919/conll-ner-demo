# Распознавание именованных сущностей на Python

Обучение — структурированный перцептрон и декодер Витерби, 10 эпох на английском CoNLL-2003. Тестовая micro-F1 — 83,41 %. Демо использует веса девятой эпохи.

[Демо в браузере](https://neroun1919.github.io/conll-ner-demo/) · [Запуск Python в Google Colab](https://colab.research.google.com/github/NerouN1919/conll-ner-demo/blob/main/ner_demo.ipynb)

## Проверить пример
Распакуйте проект и из его каталога выполните в Python 3.10 или новее:

    python example.py

Для своего текста используйте функцию из стандартного Python-модуля:

    from ner import analyse, load_model
    model = load_model("model.json.gz")
    print(analyse("John Smith visited London on Monday.", model))

Для токенов корпуса используйте tag_sentence(tokens, model). Обычный текст проходит автоматическую токенизацию. Начало и конец в результате analyse — позиции символов, правая граница не входит в упоминание.

## Повторить эксперимент

    python -m pip install -r requirements.txt
    python prepare.py
    python train.py --data data --out repeat

prepare.py скачивает три разбиения фиксированной ревизии и сверяет SHA-256. train.py обучает модель на train, выбирает эпоху по validation, затем оценивает сохранённый снимок весов на test. В каталоге repeat появятся model.json.gz, results.json и test_predictions.json. Для сравнения доступны результаты исходного запуска. В results.json находятся метрики базового словаря, результаты по классам, история обучения и сведения о среде.

## Где выполняется код

GitHub Pages раздаёт страницу, Python-модуль и модель. Распознавание выполняется в браузере с Pyodide. Для просмотра страницы из распакованного проекта запустите python -m http.server 8000, откройте http://localhost:8000/ и дождитесь загрузки Python. Для браузерной версии требуется доступ к среде Pyodide через интернет. example.py работает без сети. В Colab код выполняет виртуальная машина Google.
