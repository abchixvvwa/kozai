<div align="center">

<h1>👁️ KözAI</h1>

<p><strong>Telegram-бот для ИИ-диагностики диабетической ретинопатии</strong></p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-EfficientNet--B3-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/aiogram-3.7-2CA5E0?style=for-the-badge&logo=telegram&logoColor=white" />
  <img src="https://img.shields.io/badge/GradCAM-Визуализация-brightgreen?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Языки-RU%20%7C%20KK-orange?style=for-the-badge" />
</p>

<p><em>KözAI («Көз» — глаз, каз.) — инструмент второго мнения (Second Opinion) для предварительной оценки снимков глазного дна. Не заменяет врача.</em></p>

</div>

---

## 🇬🇧 In English

**KözAI** is a Telegram bot that screens fundus (retina) photos for **diabetic retinopathy** and grades it into 5 stages (0–4). It is built for rural Kazakhstan, where most district hospitals have the equipment to take retinal photos but no ophthalmologist to read them.

- **Model:** EfficientNet-B3 with Ben Graham preprocessing and focal loss, trained on APTOS 2019
- **Results:** 88.5% accuracy, quadratic weighted kappa 0.92 (vs. 78.0% / 0.81 for a ResNet-50 baseline)
- **Explainability:** Grad-CAM heatmaps show which areas of the retina drove each prediction, so a doctor can check it
- **Safety:** low-confidence scans (< 70%) are rejected instead of guessed
- **Interface:** Kazakh and Russian; try it at [t.me/KozzzzAI_bot](https://t.me/KozzzzAI_bot)

KözAI is a second-opinion tool. It does not replace a doctor.

---

## 📊 Метрики

| Архитектура | Accuracy | QWK |
|---|:---:|:---:|
| ResNet-50 (бейзлайн) | 78.0% | 0.81 |
| **EfficientNet-B3** | **88.5%** | **0.92** |

---

## 📌 О проекте

**KözAI** — это Telegram-бот, который принимает снимки глазного дна (фундус-фото) и с помощью глубокой нейросети классифицирует **стадию диабетической ретинопатии** (0–4) по шкале APTOS/EyePACS.

Помимо предсказания, бот генерирует **тепловую карту GradCAM**, наглядно показывающую, на какие области сетчатки опирался алгоритм при постановке диагноза.

### Ключевые возможности

| Возможность | Описание |
|---|---|
| 🔬 **5-классовая классификация** | Стадии ДР от 0 (норма) до 4 (пролиферативная) |
| 🗺️ **GradCAM визуализация** | Тепловая карта поверх оригинального снимка |
| 🛡️ **Контроль качества** | Автоматический отсев снимков с уверенностью < 70% |
| 🌐 **Двуязычный интерфейс** | Русский и Казахский языки |
| 📂 **История анализов** | Хранение последних 10 результатов для каждого пользователя |
| 📎 **Прием файлов без сжатия** | Поддержка отправки как фото и как Document |

---

## 🧠 Модель

- **Архитектура:** `EfficientNet-B3` (torchvision)
- **Предобработка:** Алгоритм Ben Graham — локальное повышение контраста через субтракцию гауссова размытия, устойчивый авто-кроп по маске яркости
- **Интерпретируемость:** `GradCAM` — градиенты относительно последнего сверточного блока (`model.features[-1]`)
- **Весь пайплайн обучения:** `model/train.ipynb` / `model/train.py`

### Стадии диабетической ретинопатии

| Стадия | Описание | Индикатор |
|:---:|---|:---:|
| **0** | Норма — патологий нет | 🟢 |
| **1** | Лёгкая — единичные микроаневризмы | 🟡 |
| **2** | Умеренная — кровоизлияния, экссудаты | 🟠 |
| **3** | Тяжёлая — множественные внутриретинальные патологии | 🔴 |
| **4** | Пролиферативная — критическая стадия, срочно к врачу | 🩸 |

---

## 🗂️ Структура проекта

```
kozai/
├── bot/
│   ├── bot.py          # Основная логика бота (aiogram 3)
│   └── messages.py     # Все тексты на RU и KK
├── model/
│   ├── predict.py      # Инференс EfficientNet-B3 + GradCAM
│   ├── best_model.pth  # Веса обученной модели (~41 MB)
│   ├── dataset.py      # Класс датасета для обучения
│   ├── preprocess.py   # Утилиты предобработки
│   ├── train.py        # Скрипт обучения
│   └── train.ipynb     # Jupyter-ноутбук обучения
├── data/
│   ├── train.csv       # Разметка обучающей выборки
│   ├── test.csv        # Разметка тестовой выборки
│   ├── train_images/   # Снимки для обучения
│   ├── test_images/    # Снимки для теста
│   └── temp/           # Временные файлы (авто-очищается)
├── history/            # JSON-файлы истории пользователей
├── config.py
├── requirements.txt
└── README.md
```

---

## 🚀 Установка и запуск

### 1. Клонировать репозиторий

```bash
git clone https://github.com/abchixvvwa/kozai.git
cd kozai
```

### 2. Создать виртуальное окружение

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Установить зависимости

```bash
pip install -r requirements.txt
```

> **Примечание:** PyTorch устанавливается отдельно. Выберите нужный вариант на [pytorch.org](https://pytorch.org/get-started/locally/):
> ```bash
> # CPU-версия
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> ```

### 4. Настроить токен бота

Откройте `bot/bot.py` и вставьте ваш токен от [@BotFather](https://t.me/BotFather):

```python
BOT_TOKEN = "ВАШ_ТОКЕН_СЮДА"
```

Или используйте `.env` файл:

```env
BOT_TOKEN=ВАШ_ТОКЕН_СЮДА
```

### 5. Запустить бота

```bash
python bot/bot.py
```

```
🚀 PRO-Бот KözAI запущен и готов к работе!
✅ УЛЬТИМАТИВНАЯ модель EfficientNet-B3 загружена!
```

---

## 💬 Команды бота

| Команда | Описание |
|---|---|
| `/start` | Начало работы, выбор языка |
| `/help` | Инструкция по использованию и типам снимков |
| `/history` | Последние 10 результатов анализа |
| `/stop` | Сброс сессии |

**Для анализа:** просто отправьте снимок глазного дна как **фото** или как **файл (Документ)** для сохранения максимального качества.

---

## ⚠️ Важные замечания

> **Бот анализирует ТОЛЬКО снимки глазного дна (фундус-фото),** сделанные на специализированном медицинском оборудовании (офтальмоскопе). Обычные фото глаза со смартфона не подходят — сетчатка находится внутри глаза.

> **KözAI — вспомогательный инструмент** для оценки рисков (Second Opinion). Окончательный диагноз ставит только врач-офтальмолог.

---

## 📦 Полные зависимости

```
aiogram==3.7.0
aiohttp==3.9.5
torch
torchvision
opencv-python
Pillow
numpy
```

---

## 🏋️ Обучение модели

Данные и ноутбук обучения находятся в `model/train.ipynb`. Датасет совместим с форматом [APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection).

```bash
# Запуск обучения через скрипт
python model/train.py
```

После обучения замените `model/best_model.pth` на новые веса.

---

## 📄 Лицензия

MIT License — свободное использование с сохранением авторства.

---

<div align="center">
  <sub>Сделано с ❤️ для помощи в ранней диагностике диабетической ретинопатии</sub>
</div>