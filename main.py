from fastapi import FastAPI, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from openai import OpenAI
from dotenv import load_dotenv
import os

# Cargar variables
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI(title="AI Code Translator", version="2.4 - Native PySpark Mode")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/translate")
async def translate_code(
    request: Request,
    target_language: str = Query("PySpark", description="Lenguaje destino")
):
    source_code = (await request.body()).decode("utf-8")

    prompt = f"""
    Eres un traductor experto de SQL a {target_language}.

    Convierte el siguiente código SQL al lenguaje {target_language} usando **únicamente** funciones nativas de PySpark DataFrame API.
    No uses spark.sql ni consultas con triple comilla.
    Usa transformaciones con select(), withColumn(), when(), col(), regexp_replace(), row_number(), etc.
    Incluye imports y creación de SparkSession al inicio.
    No agregues comentarios ni texto explicativo. Devuelve solo código limpio.
    No uses comillas triples ni formato Markdown (sin ```python ni ```).

    Código original:
    {source_code}
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Eres un traductor experto en SQL y PySpark DataFrame API."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )

        translated = response.choices[0].message.content.strip()
        translated = (
            translated.replace("```python", "")
                      .replace("```", "")
                      .strip("`")
                      .strip()
        )

        return PlainTextResponse(translated, media_type="text/plain")

    except Exception as e:
        return PlainTextResponse(str(e), media_type="text/plain")