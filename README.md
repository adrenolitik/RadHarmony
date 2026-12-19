<p align="center">
  <img src="docs/figs/icon.jpg" alt="RadHarmony" width="400"/>
</p>

[![Tests](https://github.com/f10409/RadHarmony/actions/workflows/tests.yml/badge.svg)](https://github.com/f10409/RadHarmony/actions/workflows/tests.yml)

**RadHarmony** даёт единый интерфейс для множества публичных рентгенологических датасетов и фундаментальных моделей. Гармонизатор читает исходные файлы датасета и создаёт одну гармонизированную таблицу. Класс датасета — это PyTorch `Dataset`, построенный на [MONAI](https://monai.io/), с одинаковыми ключами сэмпла для каждого датасета. Эвалуатор принимает любой датасет и энкодер рецепта бэкбона, и выдаёт одну и ту же таблицу результатов для всех. Генерация отчётов использует генератор отчётов вместо энкодера.

Датасеты Chest X-ray имеют полную поддержку. Большинство CT, MRI и других рентгенографических датасетов находятся в стадии бета. [Каталог датасетов](https://f10409.github.io/RadHarmony/reference/datasets/index.html) помечает их.

**Гармонизация датасетов:** загрузка множества источников в один формат.

![Демонстрация датасета](docs/figs/demo_dataset.gif)

**Оценка моделей:** зондирование признаков энкодеров фундаментальных моделей на датасетах.

![Демонстрация эвалуатора](docs/figs/demo_evaluator.gif)

## Установка

RadHarmony требует Python 3.10 или новее. Рекомендуем [uv](https://docs.astral.sh/uv/). Базовая установка даёт гармонизаторы, классы датасетов, эвалуаторы и PyTorch.

<!-- block: run=skip reason="installs packages" -->
```bash
git clone https://github.com/f10409/RadHarmony.git
cd RadHarmony
uv venv
source .venv/bin/activate
uv pip install -e .
```

Экстра добавляет пакеты одного бэкбона, приложения или ноутбуков. Укажите имя экстры в скобках. Можно задать несколько экстр.

<!-- block: run=skip reason="installs packages" -->
```bash
uv pip install -e ".[raddino]"
uv pip install -e ".[model,app]"
```

Каждому экстре генератора отчётов (`chexagent_gen`, `maira2_gen`, `medgemma_gen`) нужен свой venv. Страница [Установка](https://f10409.github.io/RadHarmony/get-started/install.html#extras) перечисляет все экстры. [Более одного venv](https://f10409.github.io/RadHarmony/get-started/install.html#more-than-one-venv) перечисляет экстры, которые не могут разделять venv.

В репозитории есть навыки для Claude Code в `.claude/skills/` (использование пакета, добавление датасета или бэкбона, ревью, исправления). См. [Навыки для Claude Code](https://f10409.github.io/RadHarmony/get-started/install.html#claude-code-skills), как использовать их в другом проекте.

## Пример

Этот блок запускает линейный пробинг с признаками RAD-DINO на Montgomery County CXR (138 снимков грудной клетки, 1 метка: `tuberculosis`), с 5 фолдами. Нужен экстра `raddino` и GPU. Замените `/data/MontgomerySet/CXR_png/` на папку с вашими изображениями. [Ваш первый бенчмарк за 10 минут](https://f10409.github.io/RadHarmony/get-started/first-benchmark.html) скачивает данные и запускает этот пример пошагово.

<!-- block: run=gpu timeout=600 -->
```python
from radharmony.dataset import MontgomeryCXRDataset
from radharmony.evaluator import LinearProbeEvaluator
from radharmony.evaluator.backbones import make_raddino

transform, encoder = make_raddino(device="cuda")
ds = MontgomeryCXRDataset(
    base_image_dir="/data/MontgomerySet/CXR_png/", transform=transform, output_cls=True, cache_dir=None
)
ev = LinearProbeEvaluator(encoder, dataset=ds, n_folds=5, output_dir="outputs/first_benchmark")
results = ev.evaluate()
ev.save_results(results)  # writes results.csv and results_summary.csv
print(results.groupby("label")["auroc"].mean().round(3).to_dict())
# {'macro_average': 0.971, 'tuberculosis': 0.971}
```

## Документация

Вики находится по адресу [f10409.github.io/RadHarmony](https://f10409.github.io/RadHarmony/index.html).

- Начало работы: [Установка](https://f10409.github.io/RadHarmony/get-started/install.html),
  [Ваш первый бенчмарк за 10 минут](https://f10409.github.io/RadHarmony/get-started/first-benchmark.html),
  [Концепции](https://f10409.github.io/RadHarmony/get-started/concepts.html).
- Практические руководства, например
  [Загрузка датасета и выбор выходов](https://f10409.github.io/RadHarmony/how-to/load-a-dataset.html),
  [Запуск пробинга](https://f10409.github.io/RadHarmony/how-to/run-a-probe.html) и
  [Добавление датасета](https://f10409.github.io/RadHarmony/how-to/add-a-dataset.html). На
  [главной странице вики](https://f10409.github.io/RadHarmony/index.html#the-4-parts-of-this-wiki) перечислены все руководства.
- Справочник: [Каталог датасетов](https://f10409.github.io/RadHarmony/reference/datasets/index.html),
  [Эвалуаторы](https://f10409.github.io/RadHarmony/reference/evaluators/index.html),
  [Бэкбоны](https://f10409.github.io/RadHarmony/reference/backbones/index.html).

## Что в RadHarmony

- Датасеты: датасеты Chest X-ray с метками, боксами, масками, отчётами или вопросами и ответами, а также CT, MRI и другие рентгенографические датасеты. Примеры: CheXpert, MIMIC-CXR, VinDr-CXR, PadChest, SIIM-ACR Pneumothorax, Montgomery County CXR, CT-RATE. [Каталог датасетов](https://f10409.github.io/RadHarmony/reference/datasets/index.html) списает все датасеты и их ключи реестра.
- Эвалуаторы: линейные, kNN, SVM и прототипные пробы, zero-shot, fine-tune, 3 сегментационные головы (линейная, conv и UPerNet), генерация отчётов и визуальное ответание на вопросы (VQA). См. [Эвалуаторы](https://f10409.github.io/RadHarmony/reference/evaluators/index.html).
- Рецепты бэкбонов: функция `make_<name>()` для каждой модели, например `make_raddino`, `make_biomed_clip` и `make_medsiglip`. См. [Бэкбоны](https://f10409.github.io/RadHarmony/reference/backbones/index.html).
- Ноутбуки: туториалы в [`notebooks/tutorials/`](notebooks/tutorials/). Начните с [`radharmony_hands_on.ipynb`](notebooks/tutorials/radharmony_hands_on.ipynb). Ноутбуки сравнения бэкбонов в [`notebooks/evaluator/`](notebooks/evaluator/). Ноутбуки мастер-класса datathon26 в [`datathon26/`](datathon26/). Начните с [`datathon26/README.md`](datathon26/README.md).
- Модуль Datathon26: `radharmony.datathon26` оценивает эмбеддинги и отчёты внешнего сервиса инференса. См. [Модуль Datathon26](https://f10409.github.io/RadHarmony/reference/datathon26.html).
- Приложение: веб-страница Gradio показывает сэмплы датасета с боксами и масками на изображении. См. [Использование приложения](https://f10409.github.io/RadHarmony/how-to/use-the-app.html).
- RH-DINO: энкодер изображений Chest X-ray. Это DINOv3 после дополнительного предобучения на шести публичных датасетах Chest X-ray, загружаемых через RadHarmony (кейс-стади статьи). [`model/rh_dino/`](model/rh_dino/) содержит код оценки и ноутбуки. Веса пока не публичны. Они появятся на Hugging Face при публикации статьи.

## Участники

[Лаборатория HITI](https://www.hitilab.com/) Эморийского университета разрабатывает и поддерживает RadHarmony. Участники:

- **Frank Li** ([@f10409](https://github.com/f10409))
- **Bardia Khosravi** ([@BardiaKh](https://github.com/BardiaKh))
- **Judy Gichoya** ([@judywawira](https://github.com/judywawira))
- **Reza Chavoshi**
- **Theo Dapamede** ([@theodapamede](https://github.com/theodapamede))
- Другие участники лаборатории HITI Lab

## Цитирование

Если вы используете RadHarmony в исследованиях, просьба ссылаться:

> Li, F., Khosravi, B., Chavoshi, M., Dapamede, T., Jeon, Y., Newsome, J., Trivedi, H., & Gichoya, J. (2026). *RadHarmony: Radiological Data Handling in the Era of Agentic AI*. arXiv:2607.27235. https://arxiv.org/abs/2607.27235

```bibtex
@article{li2026radharmony,
  title   = {RadHarmony: Radiological Data Handling in the Era of Agentic AI},
  author  = {Li, Frank and Khosravi, Bardia and Chavoshi, Mohammadreza and Dapamede, Theo and Jeon, YoungSeok and Newsome, Janice and Trivedi, Hari and Gichoya, Judy},
  journal = {arXiv preprint arXiv:2607.27235},
  year    = {2026},
}
```