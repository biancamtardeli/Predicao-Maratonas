import pandas as pd
import unicodedata

df = pd.read_csv("dados_das_maratonas_original.csv", encoding="utf-8")

# Normaliza o nome apenas para mapear (tira espaços extras, acentos e deixa minúsculo)
def normalizar(texto):
    texto = str(texto).strip().lower()
    texto = " ".join(texto.split())
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")

chaves = df["Nome"].apply(normalizar)
unicos = pd.unique(chaves)
mapa = {nome: f"Estudante_{i+1:03d}" for i, nome in enumerate(unicos)}

df["Nome"] = chaves.map(mapa)
df.to_csv("dados_das_maratonas.csv", index=False, encoding="utf-8")
print(f"Anonimização concluída: {len(unicos)} competidores únicos.")