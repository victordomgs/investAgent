import yfinance as yf
import pandas as pd
import json
import os
import time
from datetime import datetime
from config import llm
from langchain_core.messages import HumanMessage

# ── Rutas ─────────────────────────────────────────────────────────────
DIR_DATA  = "data"
DIR_CACHE = "cache"
CACHE_FILE = os.path.join(DIR_CACHE, "metricas_cache.csv")
os.makedirs(DIR_CACHE, exist_ok=True)

# ETFs que se incluirán completos en la cartera (sin desgranar)
ETFS_BASE = {
    "URTH": "MSCI World completo",
    "IVV":  "S&P 500 completo",
    "QQQM": "NASDAQ 100 completo",
}

# ── 1. Carga holdings desde CSV de iShares ────────────────────────────
def cargar_holdings(filepath: str, indice: str) -> pd.DataFrame:
    try:
        import xml.etree.ElementTree as ET

        with open(filepath, "rb") as f:
            contenido = f.read()

        # Elimina el BOM y parsea el XML
        contenido = contenido.lstrip(b'\xef\xbb\xbf')
        root = ET.fromstring(contenido)

        # Namespace del SpreadsheetML
        ns = {
            "ss": "urn:schemas-microsoft-com:office:spreadsheet"
        }

        # Busca la primera hoja
        worksheet = root.find(".//ss:Worksheet", ns)
        if worksheet is None:
            print(f"No se encontró hoja en {filepath}")
            return pd.DataFrame()

        table = worksheet.find("ss:Table", ns)
        if table is None:
            print(f"No se encontró tabla en {filepath}")
            return pd.DataFrame()

        filas = table.findall("ss:Row", ns)

        # Extrae todas las filas como listas de texto
        datos = []
        for fila in filas:
            celdas = fila.findall("ss:Cell", ns)
            valores = []
            for celda in celdas:
                data_node = celda.find("ss:Data", ns)
                valores.append(data_node.text.strip() if data_node is not None and data_node.text else "")
            datos.append(valores)

        if not datos:
            print(f"Sin datos en {filepath}")
            return pd.DataFrame()

        # Busca la fila de cabecera (la que contiene 'Ticker')
        header_idx = 0
        for i, fila in enumerate(datos):
            if any("ticker" in str(v).lower() for v in fila):
                header_idx = i
                break

        headers = datos[header_idx]
        filas_datos = datos[header_idx + 1:]

        # Normaliza longitud de filas
        max_len = len(headers)
        filas_datos = [f + [""] * (max_len - len(f)) for f in filas_datos if any(v for v in f)]

        df = pd.DataFrame(filas_datos, columns=headers)
        print(f"    Columnas encontradas en {indice}: {list(df.columns[:10])}")

        # Mapea columnas flexiblemente
        col_map = {}
        for col in df.columns:
            col_lower = str(col).lower().strip()
            if "ticker" in col_lower:
                col_map[col] = "ticker"
            elif "name" in col_lower:
                col_map[col] = "nombre"
            elif "weight" in col_lower:
                col_map[col] = "peso_indice"

        df = df.rename(columns=col_map)

        if "ticker" not in df.columns:
            print(f"No se encontró columna Ticker en {filepath}")
            print(f"     Columnas disponibles: {list(df.columns)}")
            return pd.DataFrame()

        if "peso_indice" not in df.columns:
            df["peso_indice"] = 0.0
        if "nombre" not in df.columns:
            df["nombre"] = "N/A"

        df = df[["ticker", "nombre", "peso_indice"]].dropna(subset=["ticker"])
        df = df[df["ticker"].astype(str).str.len() <= 10]
        df = df[df["ticker"].astype(str).str.strip() != ""]
        df = df[~df["ticker"].astype(str).str.contains("Cash|CASH|^-$", na=True)]
        df["indice"] = indice
        df["peso_indice"] = pd.to_numeric(df["peso_indice"], errors="coerce").fillna(0)

        print(f"{indice}: {len(df)} empresas cargadas")
        return df

    except Exception as e:
        import traceback
        print(f"Error cargando {filepath}: {e}")
        traceback.print_exc()
        return pd.DataFrame()
    
# ── 2. Carga y deduplica todos los índices ────────────────────────────
def cargar_todos_los_indices() -> pd.DataFrame:
    archivos = {
        "SP500":      os.path.join(DIR_DATA, "sp500_holdings.xls"),
        "NASDAQ100":  os.path.join(DIR_DATA, "nasdaq100_holdings.xls"),
        "MSCI_WORLD": os.path.join(DIR_DATA, "msci_world_holdings.xls"),
    }

    dfs = []
    for indice, filepath in archivos.items():
        if not os.path.exists(filepath):
            print(f"No encontrado: {filepath} — omitiendo")
            continue
        dfs.append(cargar_holdings(filepath, indice))

    if not dfs:
        raise FileNotFoundError("No se encontró ningún XLS en la carpeta data/")

    df_total = pd.concat(dfs, ignore_index=True)

    df_dedup = (
        df_total
        .sort_values("peso_indice", ascending=False)
        .drop_duplicates(subset=["ticker"])
        .reset_index(drop=True)
    )

    print(f"\nTotal empresas únicas tras deduplicar: {len(df_dedup)}")
    return df_dedup

# ── 3. Descarga métricas con caché ────────────────────────────────────
def descargar_metricas(df_empresas: pd.DataFrame) -> pd.DataFrame:
    # Carga caché si existe
    if os.path.exists(CACHE_FILE):
        cache = pd.read_csv(CACHE_FILE)
        fecha_cache = datetime.fromtimestamp(os.path.getmtime(CACHE_FILE))
        dias = (datetime.now() - fecha_cache).days
        print(f"Caché encontrada ({len(cache)} empresas, hace {dias} días)")

        tickers_cache = set(cache["ticker"].str.upper())
        tickers_nuevos = [t for t in df_empresas["ticker"] if t.upper() not in tickers_cache]

        if not tickers_nuevos:
            print("Todos los tickers están en caché\n")
            return cache
        else:
            print(f"{len(tickers_nuevos)} tickers nuevos para descargar")
            df_nuevos = df_empresas[df_empresas["ticker"].isin(tickers_nuevos)]
    else:
        cache = pd.DataFrame()
        df_nuevos = df_empresas
        print(f"Sin caché. Descargando {len(df_nuevos)} empresas...")

    # Descarga las que faltan
    datos = []
    total = len(df_nuevos)
    for idx, row in df_nuevos.iterrows():
        ticker = row["ticker"]
        if idx % 50 == 0:
            print(f"    → {idx}/{total} descargados...")
        try:
            info = yf.Ticker(ticker).info
            datos.append({
                "ticker":         ticker,
                "nombre":         info.get("shortName", row.get("nombre", "N/A")),
                "sector":         info.get("sector", "N/A"),
                "pais":           info.get("country", "N/A"),
                "precio":         info.get("currentPrice") or info.get("previousClose"),
                "per":            info.get("trailingPE"),
                "roe":            info.get("returnOnEquity"),
                "deuda_eq":       info.get("debtToEquity"),
                "market_cap":     info.get("marketCap"),
                "crec_ingresos":  info.get("revenueGrowth"),
                "margen":         info.get("profitMargins"),
                "dividendo":      info.get("dividendYield"),
                "beta":           info.get("beta"),
                "indice":         row.get("indice", "N/A"),
                "peso_indice":    row.get("peso_indice", 0),
            })
            time.sleep(0.1)  # Evita rate limiting
        except Exception:
            pass

    df_nuevos_metricas = pd.DataFrame(datos)

    # Merge con caché existente
    if not cache.empty and not df_nuevos_metricas.empty:
        df_final = pd.concat([cache, df_nuevos_metricas], ignore_index=True)
    elif not df_nuevos_metricas.empty:
        df_final = df_nuevos_metricas
    else:
        df_final = cache

    # Guarda caché actualizada
    df_final.to_csv(CACHE_FILE, index=False)
    print(f"Caché guardada en {CACHE_FILE}\n")

    return df_final

# ── 4. Scoring de empresas ────────────────────────────────────────────
def puntuar_empresas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[df["precio"].notna() & df["market_cap"].notna()]

    def norm(serie, inverso=False):
        s = pd.to_numeric(serie, errors="coerce").fillna(0)
        rng = s.max() - s.min()
        if rng == 0:
            return s * 0
        n = (s - s.min()) / rng
        return 1 - n if inverso else n

    df["score"] = (
        norm(1 / df["per"].fillna(999).replace(0, 999))  * 20 +  # Valor
        norm(df["roe"].fillna(0))                          * 25 +  # Calidad
        norm(df["crec_ingresos"].fillna(0))                * 25 +  # Crecimiento
        norm(df["margen"].fillna(0))                       * 15 +  # Rentabilidad
        norm(df["dividendo"].fillna(0))                    * 10 +  # Dividendo
        norm(df["beta"].fillna(1), inverso=True)           * 5     # Baja volatilidad
    ).round(2)

    return df.sort_values("score", ascending=False)

# ── 5. El LLM construye la estrategia ────────────────────────────────
def llm_construye_estrategia(df_scored: pd.DataFrame, capital: float) -> dict:
    # Pasa el Top 30 al LLM para no saturar el contexto
    top = df_scored.head(30)[["ticker", "nombre", "sector", "pais", "score",
                               "per", "roe", "crec_ingresos", "dividendo", "beta"]].to_string(index=False)

    prompt = f"""
Eres un gestor de fondos con visión global. El inversor tiene {capital}€ 
con perfil mixto (estabilidad + crecimiento + algo de dividendo).

Tienes disponibles también estos ETFs completos si quieres usarlos como base:
- IVV: S&P 500 completo
- QQQM: NASDAQ 100 completo  
- URTH: MSCI World completo

TOP 30 empresas seleccionadas por scoring fundamental:
{top}

Construye la cartera óptima:
- Puedes combinar ETFs completos + empresas individuales
- Máximo 12 posiciones en total
- Diversifica por sector y geografía
- Asigna peso % a cada posición (deben sumar exactamente 100)

Responde ÚNICAMENTE con JSON válido, sin texto adicional:
{{
  "razonamiento": "estrategia global en 3-4 líneas",
  "activos": [
    {{
      "ticker": "TICKER",
      "tipo": "ETF o Empresa",
      "peso": 20,
      "razon": "motivo concreto en 1 línea"
    }}
  ]
}}
"""
    respuesta = llm.invoke([HumanMessage(content=prompt)])
    texto = respuesta.content.strip()

    if "```" in texto:
        partes = texto.split("```")
        texto = partes[1] if len(partes) > 1 else partes[0]
        if texto.startswith("json"):
            texto = texto[4:]

    return json.loads(texto.strip())

# ── 6. Construye cartera con precios reales ───────────────────────────
def construir_cartera(estrategia: dict, df_metricas: pd.DataFrame, capital: float) -> pd.DataFrame:
    filas = []
    for activo in estrategia["activos"]:
        ticker = activo["ticker"]

        # Busca precio en métricas o descarga directo para ETFs
        match = df_metricas[df_metricas["ticker"].str.upper() == ticker.upper()]
        if not match.empty:
            precio = match["precio"].values[0]
        else:
            try:
                precio = yf.Ticker(ticker).info.get("previousClose")
            except Exception:
                precio = None

        if not precio:
            print(f"Sin precio para {ticker}, omitiendo")
            continue

        capital_asignado = capital * activo["peso"] / 100
        acciones = max(1, int(capital_asignado / precio))
        invertido = round(acciones * precio, 2)

        filas.append({
            "Ticker":     ticker,
            "Tipo":       activo["tipo"],
            "Peso%":      activo["peso"],
            "Precio$":    round(precio, 2),
            "Capital€":   round(capital_asignado, 2),
            "Acciones":   acciones,
            "Invertido€": invertido,
            "Razón":      activo["razon"],
        })

    return pd.DataFrame(filas)

# ── 7. Resumen final ──────────────────────────────────────────────────
def resumen_final(df_cartera: pd.DataFrame, estrategia: dict, capital: float) -> str:
    total = df_cartera["Invertido€"].sum()
    tabla = df_cartera[["Ticker", "Tipo", "Peso%", "Precio$", "Acciones", "Invertido€"]].to_string(index=False)

    prompt = f"""
Eres un asesor financiero senior. Presenta esta cartera al cliente de forma clara:

ESTRATEGIA: {estrategia['razonamiento']}

CARTERA:
{tabla}

Capital total:    {capital:,.2f}€
Capital invertido: {total:,.2f}€
Liquidez restante: {capital - total:,.2f}€

Proporciona un informe con:
1. Resumen ejecutivo (qué tipo de cartera es y por qué)
2. Distribución por tipo (ETFs vs empresas) y por geografía
3. Perfil de riesgo resultante (conservador/moderado/agresivo)
4. Los 3 activos más importantes y su rol en la cartera
5. Riesgos principales a vigilar
6. Qué hacer con la liquidez sobrante

Responde en español, de forma clara y profesional.
"""
    return llm.invoke([HumanMessage(content=prompt)]).content

# ── 8. Función principal ──────────────────────────────────────────────
def ejecutar_screener(capital: float):
    print(f"\n{'='*60}")
    print(f"CARTERA GLOBAL MIXTA — {capital:,.0f}€")
    print(f"{'='*60}\n")

    print("Paso 1/5 — Cargando componentes de los índices...")
    df_indices = cargar_todos_los_indices()

    print("\nPaso 2/5 — Descargando métricas (con caché)...")
    df_metricas = descargar_metricas(df_indices)

    print("Paso 3/5 — Puntuando empresas...")
    df_scored = puntuar_empresas(df_metricas)
    print(f"  → {len(df_scored)} empresas puntuadas\n")

    print("Paso 4/5 — El agente construye la estrategia...")
    estrategia = llm_construye_estrategia(df_scored, capital)

    print("\nPaso 5/5 — Calculando posiciones...")
    df_cartera = construir_cartera(estrategia, df_metricas, capital)

    print("\nCARTERA FINAL:")
    print("="*60)
    print(df_cartera.to_string(index=False))

    print("\nINFORME DEL AGENTE:\n")
    informe = resumen_final(df_cartera, estrategia, capital)
    print("="*60)
    print(informe)
    print("="*60)

    return df_cartera, informe