import pickle
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

@st.cache_resource
def load_artifacts(path="ridge_model_artifacts.pkl"):
    with open(path, "rb") as f:
        artifacts = pickle.load(f)
    return artifacts

artifacts = load_artifacts()

model = artifacts["model"]
columns_nan = artifacts["columns_nan"]
medians = artifacts["medians"]
numeric_feature_cols = artifacts["numeric_feature_cols"]
cat_cols = artifacts["cat_cols"]
ohe_columns = artifacts["ohe_columns"]

def preprocess_numeric_cols(df):
    """
    Та же логика, что в ноутбуке:
    - mileage, engine, max_power -> float
    - torque -> число + max_torque_rpm
    """
    for column in ['mileage', 'engine', 'max_power']:
        df[column] = (
            df[column]
            .astype(str)
            .str.extract(r'([\d\.]+)')[0]
            .astype(float)
        )

    torque_val = (
        df['torque']
        .astype(str)
        .str.extract(r'([\d\.]+)')[0]
        .astype(float)
    )

    torque_rpm = (
        df['torque']
        .astype(str)
        .str.extract(r'@?\s*([\d\.]+)\s*rpm', flags=re.IGNORECASE)[0]
        .astype(float)
    )

    df['torque'] = torque_val
    df['max_torque_rpm'] = torque_rpm

    return df


def fill_nans_and_types(df):
    """
    Заполняем пропуски медианами (из train) и приводим типы.
    """
    df[columns_nan] = df[columns_nan].fillna(medians)

    df['engine'] = df['engine'].astype(int)
    df['seats'] = df['seats'].astype(int)

    return df


def build_feature_matrix(df_raw):
    """
    Принимает сырой df с тем же форматом, как cars_train.csv,
    возвращает матрицу признаков с колонками, совпадающими с обучением.
    """

    df = df_raw.copy()

    df = preprocess_numeric_cols(df)
    df = fill_nans_and_types(df)

    X_num = df[numeric_feature_cols].copy()

    X_cat = X_num.copy()
    X_cat['name'] = df['name'].values
    X_cat['fuel'] = df['fuel'].values
    X_cat['seller_type'] = df['seller_type'].values

    X_cat_encoded = pd.get_dummies(X_cat, columns=cat_cols, drop_first=True)

    X_cat_encoded = X_cat_encoded.reindex(columns=ohe_columns, fill_value=0)

    return X_cat_encoded


def predict_prices(df_raw):
    X = build_feature_matrix(df_raw)
    preds = model.predict(X)
    return preds

st.set_page_config(page_title="Car Price ML App", layout="wide")
st.title("🚗 Предсказание стоимости автомобилей + EDA")

st.markdown("""
Моё приложение:
- Показывает базовый **EDA** по данным,
- Позволяет загрузить CSV или ввести признаки одной машины,
- Предсказывает **selling_price** с помощью обученной Ridge-модели,
- Визуализирует **веса модели**.
""")

mode = st.sidebar.selectbox(
    "Режим работы:",
    ["EDA на данных", "Предсказание по CSV", "Ручной ввод одного объекта", "Веса модели"]
)

@st.cache_data
def load_default_train():
    url = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
    df = pd.read_csv(url)
    return df

if mode == "EDA на данных":
    st.subheader("📊 EDA по тренировочному датасету")

    df = load_default_train()
    st.write(f"Размер данных: {df.shape[0]} строк × {df.shape[1]} столбцов")
    st.dataframe(df.head())

    num_cols = df.select_dtypes(include="number").columns.tolist()

    tab_desc, tab_hist, tab_scatter, tab_corr = st.tabs(
        ["Описание", "Гистограммы", "Scatter plot", "Корреляции"]
    )

    with tab_desc:
        st.subheader("Описательная статистика")
        st.dataframe(df[num_cols].describe().T)

    with tab_hist:
        st.subheader("Гистограмма")
        col = st.selectbox("Признак", num_cols)
        bins = st.slider("bins", 5, 100, 30)

        fig, ax = plt.subplots()
        ax.hist(df[col].dropna(), bins=bins)
        ax.set_title(f"Распределение {col}")
        st.pyplot(fig)

    with tab_scatter:
        st.subheader("Диаграмма рассеяния")
        if len(num_cols) < 2:
            st.info("Нужно минимум 2 числовых признака.")
        else:
            x = st.selectbox("X", num_cols)
            y = st.selectbox("Y", [c for c in num_cols if c != x])

            fig2, ax2 = plt.subplots()
            ax2.scatter(df[x], df[y], alpha=0.5)
            ax2.set_xlabel(x)
            ax2.set_ylabel(y)
            ax2.set_title(f"{x} vs {y}")
            st.pyplot(fig2)

    with tab_corr:
        st.subheader("Корреляционная матрица")
        corr = df[num_cols].corr()
        st.dataframe(corr)

        fig3, ax3 = plt.subplots(figsize=(8, 6))
        cax = ax3.imshow(corr.values, cmap="coolwarm")
        ax3.set_xticks(range(len(num_cols)))
        ax3.set_yticks(range(len(num_cols)))
        ax3.set_xticklabels(num_cols, rotation=90)
        ax3.set_yticklabels(num_cols)
        fig3.colorbar(cax)
        st.pyplot(fig3)

elif mode == "Предсказание по CSV":
    st.subheader("📂 Загрузка CSV с объектами")

    uploaded_file = st.file_uploader("Загрузите CSV в том же формате, что cars_test.csv", type=["csv"])

    if uploaded_file is not None:
        df_input = pd.read_csv(uploaded_file)
        st.write("Первые строки загруженного файла:")
        st.dataframe(df_input.head())

        if st.button("Сделать предсказание"):
            preds = predict_prices(df_input)
            df_output = df_input.copy()
            df_output["predicted_selling_price"] = preds
            st.subheader("Результат:")
            st.dataframe(df_output.head(20))

            csv_out = df_output.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Скачать результат в CSV",
                data=csv_out,
                file_name="predictions.csv",
                mime="text/csv"
            )
    else:
        st.info("Пожалуйста, загрузите CSV-файл.")

elif mode == "Ручной ввод одного объекта":
    st.subheader("✍️ Ручной ввод параметров автомобиля")

    col1, col2 = st.columns(2)

    with col1:
        year = st.number_input("Year", min_value=1990, max_value=2025, value=2015)
        km_driven = st.number_input("km_driven", min_value=0, value=50000)
        mileage = st.text_input("mileage (например '18.0 kmpl')", "18.0 kmpl")
        engine = st.text_input("engine (например '1197 CC')", "1197 CC")
        max_power = st.text_input("max_power (например '82.0 bhp')", "82.0 bhp")

    with col2:
        torque = st.text_input("torque (например '113.0Nm@ 4000rpm')", "113Nm@ 4000rpm")
        seats = st.number_input("seats", min_value=2, max_value=10, value=5)
        fuel = st.selectbox("fuel", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
        seller_type = st.selectbox("seller_type", ["Individual", "Dealer", "Trustmark Dealer"])
        name = st.text_input("name", "Maruti Swift VXI")

    if st.button("Предсказать цену"):
        df_one = pd.DataFrame([{
            "name": name,
            "year": year,
            "selling_price": 0,
            "km_driven": km_driven,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": "Manual",
            "owner": "First Owner",
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "torque": torque,
            "seats": seats
        }])

        pred = predict_prices(df_one)[0]
        st.success(f"Предсказанная цена: {pred:,.0f} (в тех же единицах, что и selling_price)")


elif mode == "Веса модели":
    st.subheader("📐 Веса (коэффициенты) Ridge-модели")

    coefs = model.coef_
    coef_df = pd.DataFrame({
        "feature": ohe_columns,
        "coef": coefs
    })

    coef_df["abs_coef"] = coef_df["coef"].abs()
    coef_df_sorted = coef_df.sort_values("abs_coef", ascending=False)

    top_n = st.slider("Сколько самых важных признаков показать?", 5, 200, 20)

    st.write("Топ признаков по |коэффициенту|:")
    st.dataframe(coef_df_sorted.head(top_n)[["feature", "coef"]])

    fig, ax = plt.subplots(figsize=(10, 6))
    top = coef_df_sorted.head(top_n).sort_values("coef")
    ax.barh(top["feature"], top["coef"])
    ax.set_xlabel("Коэффициент")
    ax.set_title("Топ признаков по весу модели")
    st.pyplot(fig)
