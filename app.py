import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Загрузка модели и названий признаков
@st.cache_resource
def load_model():
    model = joblib.load('exoplanet_model.pkl')
    feature_names = joblib.load('feature_names.pkl')
    return model, feature_names

# Основное приложение
def main():
    st.set_page_config(page_title="Классификатор экзопланет", page_icon="🌌", layout="wide")
    
    st.title("Классификатор экзопланет")
    st.markdown("""
    Это приложение предсказывает класс экзопланеты на основе астрономических данных.
    Используется модель машинного обучения Random Forest.
    """)
    
    # Загрузка модели
    try:
        model, feature_names = load_model()
        st.success("Модель успешно загружена!")
    except:
        st.error("Ошибка загрузки модели. Убедитесь, что файлы 'exoplanet_model.pkl' и 'feature_names.pkl' находятся в той же папке.")
        return
    
    # Создание вкладок
    tab1, tab2, tab3 = st.tabs(["Загрузка файла", "Ручной ввод", "О проекте"])
    
    # Вкладка 1: Загрузка файла
    with tab1:
        st.header("Загрузка CSV файла")
        st.markdown("Загрузите CSV файл с данными для классификации")
        
        uploaded_file = st.file_uploader("Выберите CSV файл", type="csv")
        
        if uploaded_file is not None:
            try:
                # Чтение файла
                df = pd.read_csv(uploaded_file)
                st.success(f"Файл успешно загружен! Размер: {df.shape}")
                
                # Проверка наличия нужных столбцов
                missing_cols = [col for col in feature_names if col not in df.columns]
                if missing_cols:
                    st.error(f"В файле отсутствуют столбцы: {missing_cols}")
                else:
                    # Подготовка данных
                    X = df[feature_names]
                    
                    # Предсказание
                    predictions = model.predict(X)
                    probabilities = model.predict_proba(X)
                    
                    # Добавление предсказаний в DataFrame
                    df['Predicted_Class'] = predictions
                    df['Prediction_Confidence'] = np.max(probabilities, axis=1)
                    
                    # Отображение результатов
                    st.subheader("Результаты классификации")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Количество объектов", len(df))
                        st.metric("Уверенность предсказания (средняя)", f"{df['Prediction_Confidence'].mean():.2%}")
                    
                    with col2:
                        class_counts = df['Predicted_Class'].value_counts()
                        st.write("Распределение классов:")
                        for class_id, count in class_counts.items():
                            st.write(f"Класс {class_id}: {count} объектов")
                    
                    # Визуализация
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
                    
                    # График распределения классов
                    class_counts.plot(kind='bar', ax=ax1, color='skyblue')
                    ax1.set_title('Распределение предсказанных классов')
                    ax1.set_xlabel('Класс')
                    ax1.set_ylabel('Количество')
                    
                    # График уверенности предсказаний
                    ax2.hist(df['Prediction_Confidence'], bins=20, alpha=0.7, color='lightgreen')
                    ax2.set_title('Распределение уверенности предсказаний')
                    ax2.set_xlabel('Уверенность')
                    ax2.set_ylabel('Количество')
                    
                    st.pyplot(fig)
                    
                    # Скачивание результатов
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="Скачать результаты в CSV",
                        data=csv,
                        file_name="exoplanet_predictions.csv",
                        mime="text/csv"
                    )
                    
            except Exception as e:
                st.error(f"Ошибка при обработке файла: {str(e)}")
    
    # Вкладка 2: Ручной ввод
    with tab2:
        st.header("Ручной ввод параметров")
        st.markdown("Введите значения астрономических параметров для классификации")
        
        # Создание полей для ввода
        input_data = {}
        cols = st.columns(3)
        
        for i, feature in enumerate(feature_names):
            with cols[i % 3]:
                input_data[feature] = st.number_input(
                    f"{feature}",
                    value=0.0,
                    step=0.1,
                    help=f"Введите значение для {feature}"
                )
        
        # Кнопка предсказания
        if st.button("Сделать предсказание", type="primary"):
            # Преобразование введенных данных
            input_df = pd.DataFrame([input_data])
            
            # Предсказание
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0]
            
            # Отображение результатов
            st.subheader("Результат предсказания")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Предсказанный класс", f"Класс {prediction}")
                
            with col2:
                confidence = np.max(probability)
                st.metric("Уверенность предсказания", f"{confidence:.2%}")
            
            # Визуализация вероятностей
            st.subheader("Вероятности по классам")
            
            fig, ax = plt.subplots(figsize=(10, 6))
            classes = model.classes_
            bars = ax.bar([f"Класс {c}" for c in classes], probability, color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
            ax.set_ylabel('Вероятность')
            ax.set_title('Вероятности принадлежности к каждому классу')
            
            # Добавление значений на столбцы
            for bar, prob in zip(bars, probability):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{prob:.2%}', ha='center', va='bottom')
            
            st.pyplot(fig)
    
    # Вкладка 3: О проекте
    with tab3:
        st.header("О проекте")
        st.markdown("""
        ### Классификация экзопланет
        
        **Цель проекта:** Автоматическая классификация небесных тел на экзопланеты разных типов.
        
        **Используемые данные:** Астрономические параметры из каталога экзопланет NASA.
        
        **Модель:** Random Forest Classifier
        
        **Признаки:**
        - PC1, PC2, PC3 - главные компоненты
        - ra, dec - координаты
        - j_mag, h_mag, k_mag - фотометрические величины
        - planet_radius - радиус планеты
        - orbital_period - орбитальный период
        - star_teff, star_logg, star_radius, star_mass - параметры звезды
        - lc_time0 - временной параметр
        
        **Классы:**
        - 0, 1, 2, 3 - различные типы экзопланет
        
        ### 🛠 Технологии
        - Python
        - Scikit-learn
        - Streamlit
        - Pandas, NumPy
        - Matplotlib, Seaborn
        """)

if __name__ == "__main__":
    main()