# 👟 Sneaker Price Estimator

[🚀 Демо на Hugging Face](https://huggingface.co/spaces/Euphoria13s/MLprojecteuphoria)

## 📖 Описание
Приложение для:
- 🔍 Поиска похожих кроссовок по изображению  
- 💸 Предсказания цены с помощью ML-модели (CatBoost)

## ⚙️ Технологии
- TensorFlow / Keras — эмбеддинги изображений (EfficientNet)
- FAISS — поиск похожих изображений
- CatBoost — модель для предсказания цены
- Gradio — веб-интерфейс (демо)

## 📂 Структура проекта
ML_pet-project/
app.py # Gradio-приложение (Space)
train.ipynb # Ноутбук с обучением (Colab)
requirements.txt # Зависимости
artifacts/ # Модели и эмбеддинги (.npy, .cbm)
data/ # CSV + картинки (MVP-набор)
README.md
.gitignore