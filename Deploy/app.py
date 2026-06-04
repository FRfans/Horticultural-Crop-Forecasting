from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any
from model_utils import preprocess_data, forecast_sayur, backtest_sayur

app = FastAPI(title="Forecast API Sayuran")

class DataPoint(BaseModel):
    Timestamp: str
    Nama: str
    Produksi_Total: float = Field(alias="Produksi Total")
    Luas_Lahan_Total: float = Field(alias="Luas Lahan Total")

    class Config:
        allow_population_by_field_name = True

@app.post("/forecast")
def forecast_endpoint(data: List[DataPoint]) -> Dict[str, Any]:
    df = preprocess_data([d.dict(by_alias=True) for d in data])

    if df.empty:
        raise HTTPException(status_code=400, detail="Data kosong")

    results = []
    errors = []

    for nama_sayur in df["Nama"].unique():
        df_sayur = df[df["Nama"] == nama_sayur]

        # Forecast
        forecast_prod, err1 = forecast_sayur(df_sayur, nama_sayur, 'Produksi Total', target_label='Produksi Total')
        forecast_luas, err2 = forecast_sayur(df_sayur, nama_sayur, 'Luas Lahan Total', target_label='Luas Lahan Total')
        
        # Backtest
        backtest_prod = backtest_sayur(df_sayur, nama_sayur, 'Produksi Total')
        backtest_luas = backtest_sayur(df_sayur, nama_sayur, 'Luas Lahan Total')

        if err1 or err2:
            errors.append({
                "sayur": nama_sayur,
                "error_produksi": err1,
                "error_luas_lahan": err2
            })
            continue

        results.append({
            "sayur": nama_sayur,
            "forecast_produksi": forecast_prod.to_dict(orient='records'),
            "forecast_luas_lahan": forecast_luas.to_dict(orient='records'),
            "evaluasi_produksi": backtest_prod,
            "evaluasi_luas_lahan": backtest_luas
        })

    if not results:
        raise HTTPException(status_code=400, detail={
            "message": "Semua forecast gagal",
            "errors": errors
        })

    return {
        "success": True,
        "jumlah_berhasil": len(results),
        "jumlah_gagal": len(errors),
        "hasil_forecast": results,
        "gagal_forecast": errors
    }