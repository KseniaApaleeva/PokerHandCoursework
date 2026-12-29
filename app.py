
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from feature_engineering import generate_features, CARD_COLUMNS
from poker_rules import classify_hand


ROOT = Path(__file__).resolve().parent

SUITS = {
    1: "♥ Червы",
    2: "♠ Пики",
    3: "♦ Бубны",
    4: "♣ Трефы"
}

RANKS = {
    1: "A", 2: "2", 3: "3", 4: "4",
    5: "5", 6: "6", 7: "7", 8: "8",
    9: "9", 10: "10", 11: "J",
    12: "Q", 13: "K"
}

CLASSES = {
    0: "Старшая карта",
    1: "Одна пара",
    2: "Две пары",
    3: "Тройка",
    4: "Стрит",
    5: "Флеш",
    6: "Фулл-хаус",
    7: "Каре",
    8: "Стрит-флеш",
    9: "Флеш-рояль"
}


st.set_page_config(
    page_title="Poker Hand Classifier",
    page_icon="♠",
    layout="wide"
)


@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)


def get_model_name(path):

    metadata_path = (
        ROOT / "results" / path.stem / "metadata.json"
    )

    if metadata_path.exists():

        with open(metadata_path, encoding="utf-8") as file:
            metadata = json.load(file)

        return metadata.get("Модель", path.stem)

    return path.stem


st.title("♠ Распознавание покерных комбинаций")
st.caption("Курсовой проект по машинному обучению")

st.header("Выберите пять карт")

columns = st.columns(5)

default_suits = [1, 2, 3, 4, 1]
default_ranks = [10, 5, 10, 12, 1]

cards = []

for i, column in enumerate(columns):

    with column:

        st.subheader(f"Карта {i + 1}")

        suit = st.selectbox(
            "Масть",
            options=list(SUITS),
            format_func=lambda value: SUITS[value],
            index=default_suits[i] - 1,
            key=f"suit_{i}"
        )

        rank = st.selectbox(
            "Номинал",
            options=list(RANKS),
            format_func=lambda value: RANKS[value],
            index=default_ranks[i] - 1,
            key=f"rank_{i}"
        )

        color = "#be123c" if suit in (1, 3) else "#17202a"

        st.markdown(
            f"""
<div style="position:relative; width:112px; max-width:100%; aspect-ratio:5/7; margin:16px auto; border:1px solid #d1d5db; border-radius:12px; background:white; color:{color}; box-shadow:0 4px 12px #00000018;">
<div style="position:absolute; top:10px; left:12px; font-size:22px; font-weight:bold;">{RANKS[rank]}</div>
<div style="position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-size:54px;">{SUITS[suit][0]}</div>
<div style="position:absolute; bottom:10px; right:12px; font-size:22px; font-weight:bold; transform:rotate(180deg);">{RANKS[rank]}</div>
</div>
""",
            unsafe_allow_html=True
        )

        cards.append((suit, rank))


if len(set(cards)) != 5:

    st.error("Выбраны одинаковые карты. Измените комбинацию.")
    st.stop()


row = [
    value
    for card in cards
    for value in card
]

X = pd.DataFrame(
    [row],
    columns=CARD_COLUMNS
)

true_class = classify_hand(row)

st.divider()

st.subheader("Правильная комбинация")
st.success(CLASSES[true_class])

st.header("Предсказания моделей")

model_paths = sorted(
    (ROOT / "models").glob("final_*.joblib")
)

if not model_paths:

    st.warning(
        "Модели не найдены. Поместите обученные модели в папку models."
    )

    st.stop()

results = []
probabilities = {}

for path in model_paths:

    name = get_model_name(path)

    try:

        model = load_model(
            str(path),
            path.stat().st_mtime_ns
        )

        prediction = int(model.predict(X)[0])

        results.append({
            "Модель": name,
            "Предсказание": CLASSES[prediction],
            "Класс": prediction,
            "Совпадение": (
                "Да" if prediction == true_class else "Нет"
            )
        })

        if hasattr(model, "predict_proba"):

            probability = model.predict_proba(X)[0]

            probabilities[name] = pd.DataFrame({
                "Комбинация": [
                    CLASSES[int(class_id)]
                    for class_id in model.classes_
                ],
                "Вероятность, %": probability * 100
            })

    except Exception as error:

        st.error(f"{name}: {error}")


if results:

    st.dataframe(
        pd.DataFrame(results),
        hide_index=True
    )


if probabilities:

    st.header("Вероятности классов")

    st.caption(
        "Вероятности моделей не обязательно калиброваны "
        "и не являются гарантией правильного ответа."
    )

    for name, table in probabilities.items():

        with st.expander(name):

            st.bar_chart(
                table,
                horizontal=True,
                height=300,
                x="Комбинация",
                y="Вероятность, %"
            )


with st.expander("Дополнительные признаки"):

    features = generate_features(X).T

    features.columns = ["Значение"]

    st.dataframe(features)


st.divider()

st.caption(
    "Random Forest · XGBoost · "
    "UCI Poker Hand Dataset"
)
