requierements.Python
# Librerías base     pandas numpy

# Machine Learning    scikit-learn

# Interfaz web     gradio

# Base de datos (opcional para expansión)    sqlalchemy

# Importar bibliotecas necesarias
import pandas as pd
import numpy as np
import gradio as gr
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import sqlite3
from sqlite3 import Error

# 1. Cargar y preparar los datos
def load_data(filepath='destinos_turisticos_colombia.csv'):
    """Cargar datos desde CSV"""
    df = pd.read_csv(filepath)
    
    # Renombrar columnas para consistencia
    rename_dict = {
        'Atractivos principales': 'Atractivos',
        'Temporada recomendada': 'Temporada',
        'Fechas ideales': 'Fechasideales',
        'Precio promedio por noche': 'precio',
        'Presupuesto estimado': 'Presupuesto',
        'Clima típico': 'Clima',
        'Actividades recomendadas': 'Actividades'
    }
    df.rename(columns=rename_dict, inplace=True)
    
    return df

# 2. Preprocesamiento de datos
def preprocess_data(df):
    """Codificar datos categóricos"""
    df_encoded = df.copy()
    le_dict = {}
    
    # Codificar cada columna categórica
    for column in df_encoded.columns:
        le = LabelEncoder()
        df_encoded[column] = le.fit_transform(df_encoded[column])
        le_dict[column] = le
    
    return df_encoded, le_dict

# 3. Entrenar modelo
def train_model(X, y):
    """Entrenar modelo Random Forest"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluación básica
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    print(f"Train accuracy: {train_score:.2f}, Test accuracy: {test_score:.2f}")
    
    return model

# 4. Función de recomendación
def recomendar(Departamento, Atractivos, Temporada, Fechasideales, 
               precio, Presupuesto, Clima, Actividades, le_dict, model):
    """Generar recomendación basada en inputs"""
    input_data = {
        'Departamento': le_dict['Departamento'].transform([Departamento])[0],
        'Atractivos': le_dict['Atractivos'].transform([Atractivos])[0],
        'Temporada': le_dict['Temporada'].transform([Temporada])[0],
        'Fechasideales': le_dict['Fechasideales'].transform([Fechasideales])[0],
        'precio': le_dict['precio'].transform([precio])[0],
        'Presupuesto': le_dict['Presupuesto'].transform([Presupuesto])[0],
        'Clima': le_dict['Clima'].transform([Clima])[0],
        'Actividades': le_dict['Actividades'].transform([Actividades])[0]
    }
    
    input_df = pd.DataFrame([input_data])
    prediction_encoded = model.predict(input_df)[0]
    destino = le_dict['Destino'].inverse_transform([prediction_encoded])[0]
    
    return f"Te recomendamos visitar: {destino}"

# 5. Crear interfaz Gradio
def create_gradio_interface(df, model, le_dict):
    """Crear interfaz de usuario con Gradio"""
    # Obtener opciones para los dropdowns
    dropdown_options = {
        'Departamento': df['Departamento'].unique().tolist(),
        'Atractivos': df['Atractivos'].unique().tolist(),
        'Temporada': df['Temporada'].unique().tolist(),
        'Fechasideales': df['Fechasideales'].unique().tolist(),
        'precio': df['precio'].unique().tolist(),
        'Presupuesto': df['Presupuesto'].unique().tolist(),
        'Clima': df['Clima'].unique().tolist(),
        'Actividades': df['Actividades'].unique().tolist()
    }
    
    # Función wrapper para Gradio
    def recommend_wrapper(Departamento, Atractivos, Temporada, Fechasideales, 
                         precio, Presupuesto, Clima, Actividades):
        return recomendar(Departamento, Atractivos, Temporada, Fechasideales,
                         precio, Presupuesto, Clima, Actividades, le_dict, model)
    
    # Crear interfaz
    interface = gr.Interface(
        fn=recommend_wrapper,
        inputs=[
            gr.Dropdown(dropdown_options['Departamento'], label="Departamento"),
            gr.Dropdown(dropdown_options['Atractivos'], label="Atractivos"),
            gr.Dropdown(dropdown_options['Temporada'], label="Temporada"),
            gr.Dropdown(dropdown_options['Fechasideales'], label="Fechas ideales"),
            gr.Dropdown(dropdown_options['precio'], label="Precio promedio"),
            gr.Dropdown(dropdown_options['Presupuesto'], label="Presupuesto"),
            gr.Dropdown(dropdown_options['Clima'], label="Clima"),
            gr.Dropdown(dropdown_options['Actividades'], label="Actividades"),
        ],
        outputs=gr.Textbox(label="Recomendación"),
        title="🏞️ Recomendador Turístico Colombiano",
        description="Selecciona tus preferencias de viaje para recibir una recomendación personalizada",
        theme="soft",
        examples=[
            [dropdown_options['Departamento'][0], dropdown_options['Atractivos'][0], 
             dropdown_options['Temporada'][0], dropdown_options['Fechasideales'][0],
             dropdown_options['precio'][0], dropdown_options['Presupuesto'][0],
             dropdown_options['Clima'][0], dropdown_options['Actividades'][0]]
        ]
    )
    
    return interface

# Función principal
def main():
    # Cargar datos
    try:
        df = load_data('destinos_turisticos.csv')
    except FileNotFoundError:
        print("Error: Archivo de datos no encontrado.")
        return
    
    # Preprocesar datos
    df_encoded, le_dict = preprocess_data(df)
    
    # Preparar datos para modelo
    X = df_encoded.drop('Destino', axis=1)
    y = df_encoded['Destino']
    
    # Entrenar modelo
    model = train_model(X, y)
    
    # Crear y lanzar interfaz
    interface = create_gradio_interface(df, model, le_dict)
    interface.launch(server_name="0.0.0.0", server_port=7860)

if __name__ == "__main__":
    main()