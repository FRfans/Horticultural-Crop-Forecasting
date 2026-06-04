import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error

def preprocess_data(data: list):
    df = pd.DataFrame(data)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    # Pastikan kolom numerik dikonversi
    for col in ['Produksi Total', 'Luas Lahan Total']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

def forecast_sayur(df, nama_sayur, target_col, target_label=None, period=6):
    try:
        df_sayur_asli = df[(df['Nama'] == nama_sayur)].copy()
        df_sayur_asli[target_col] = pd.to_numeric(df_sayur_asli[target_col], errors='coerce')
        df_sayur_asli = df_sayur_asli[['Timestamp', target_col]].dropna()
        df_sayur_asli = df_sayur_asli[df_sayur_asli[target_col] > 0]

        df_sayur = df_sayur_asli.rename(columns={'Timestamp': 'ds', target_col: 'y'})

        if df_sayur.empty or df_sayur['y'].nunique() < 2:
            return None, f"Data '{nama_sayur}' tidak cukup untuk forecast (nilai y kurang variasi)"

        model = Prophet()
        model.fit(df_sayur)

        future = model.make_future_dataframe(periods=period, freq='MS')
        forecast = model.predict(future)

        std_yhat = forecast['yhat'].std()
        forecast['Nama'] = nama_sayur
        forecast['target'] = target_label if target_label else target_col
        forecast['yhat_plus_std'] = forecast['yhat'] + std_yhat
        forecast['yhat_minus_std'] = forecast['yhat'] - std_yhat

        # Gabungkan nilai aktual
        actual_map = df_sayur_asli.set_index('Timestamp')[target_col].to_dict()
        forecast['actual'] = forecast['ds'].map(actual_map)

        # Bersihkan nilai inf/nan
        forecast = forecast.replace([np.inf, -np.inf], np.nan).dropna(subset=['yhat'])

        return forecast[['ds', 'Nama', 'target', 'actual', 'yhat', 'yhat_lower', 'yhat_upper', 'yhat_plus_std', 'yhat_minus_std']], None
    except Exception as e:
        return None, str(e)

def backtest_sayur(df, nama_sayur, target_col):
    df_sayur = df[df['Nama'] == nama_sayur][['Timestamp', target_col]].copy()
    df_sayur[target_col] = pd.to_numeric(df_sayur[target_col], errors='coerce')
    df_sayur = df_sayur.rename(columns={'Timestamp': 'ds', target_col: 'y'})
    df_sayur = df_sayur.sort_values('ds')
    df_sayur['y'] = df_sayur['y'].interpolate(method='linear')

    if df_sayur['y'].count() < 12:
        return None

    cutoff = int(len(df_sayur) * 0.8)
    train = df_sayur.iloc[:cutoff]
    test = df_sayur.iloc[cutoff:]

    model = Prophet()
    model.fit(train)

    future = pd.DataFrame({'ds': test['ds']})
    forecast = model.predict(future)

    y_true = test['y'].values
    y_pred = forecast['yhat'].values

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "MAPE": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    }
