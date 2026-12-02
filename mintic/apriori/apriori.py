import pandas as pd
import matplotlib.pyplot as plt


def load_transactions(path):
    # ---------- 1) Leer el archivo línea por línea ----------
    transactions = []
    with open(path, "r", encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            # Ignorar líneas vacías
            if linea == "":
                continue
            # ---------- 2) Separar por comas y limpiar espacios ----------
            items = set()
            for item in linea.split(","):
                item = item.strip()
                if item != "":          # ignorar items vacíos
                    items.add(item)
            if items:
                transactions.append(items)

    return transactions


def support(transactions, itemset):
    # ---------- 1) Validación ----------
    if len(transactions) == 0:
        raise ValueError("La lista de transacciones no puede estar vacía.")

    itemset = set(itemset)

    # ---------- 2) Contar transacciones que contienen todo el itemset ----------
    contador = 0
    for trans in transactions:
        if itemset.issubset(trans):
            contador += 1

    return contador / len(transactions)


def apriori(transactions, min_support=0.05, max_len=None, verbose=False):
    # ---------- 1) Validaciones ----------
    if len(transactions) == 0:
        raise ValueError("La lista de transacciones no puede estar vacía.")
    if not (0 < min_support <= 1):
        raise ValueError("min_support debe ser mayor que 0 y menor o igual a 1.")

    n = len(transactions)
    resultados = []   # lista de (itemset, soporte)

    # ---------- 2) Nivel k=1: contar cada item individual ----------
    conteo = {}
    for trans in transactions:
        for item in trans:
            key = frozenset([item])
            conteo[key] = conteo.get(key, 0) + 1

    frecuentes = {}
    for itemset, c in conteo.items():
        if c / n >= min_support:
            frecuentes[itemset] = c / n

    if verbose:
        print(f"k=1: {len(conteo)} candidatos, {len(frecuentes)} frecuentes")

    resultados.extend(frecuentes.items())

    # ---------- 3) Niveles k >= 2 ----------
    k = 2
    while frecuentes and (max_len is None or k <= max_len):
        anteriores = list(frecuentes.keys())

        # 3.1) Unión: combinar itemsets frecuentes de tamaño k-1
        candidatos = set()
        for i in range(len(anteriores)):
            for j in range(i + 1, len(anteriores)):
                union = anteriores[i] | anteriores[j]
                if len(union) == k:
                    candidatos.add(union)

        # 3.2) Poda: todos los subconjuntos de tamaño k-1 deben ser frecuentes
        podados = []
        for cand in candidatos:
            es_valido = True
            for item in cand:
                if (cand - {item}) not in frecuentes:
                    es_valido = False
                    break
            if es_valido:
                podados.append(cand)

        # 3.3) Contar soporte solo de los candidatos que sobrevivieron
        conteo = {cand: 0 for cand in podados}
        for trans in transactions:
            for cand in podados:
                if cand.issubset(trans):
                    conteo[cand] += 1

        frecuentes = {}
        for itemset, c in conteo.items():
            if c / n >= min_support:
                frecuentes[itemset] = c / n

        if verbose:
            print(f"k={k}: {len(podados)} candidatos, {len(frecuentes)} frecuentes")

        resultados.extend(frecuentes.items())
        k += 1

    # ---------- 4) DataFrame ordenado por soporte ----------
    df = pd.DataFrame(resultados, columns=["itemsets", "support"])
    df = df.sort_values("support", ascending=False).reset_index(drop=True)
    return df


def plot_itemsets(frequent_itemsets, top_n=10):
    # ---------- 1) Tomar los top_n con mayor soporte ----------
    top = frequent_itemsets.sort_values("support", ascending=False).head(top_n)

    # ---------- 2) Etiquetas: items separados por coma ----------
    etiquetas = [", ".join(sorted(s)) for s in top["itemsets"]]

    # ---------- 3) Graficar barras horizontales ----------
    plt.figure(figsize=(9, 6))
    plt.barh(etiquetas[::-1], top["support"].values[::-1])
    plt.title(f"Top {top_n} itemsets frecuentes")
    plt.xlabel("Soporte")
    plt.ylabel("Itemset")
    plt.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.show()
    return None


if __name__ == "__main__":
    # ---------- Ejemplo de validación ----------
    T = [
        {"pan", "leche"},
        {"pan", "pañales", "cerveza", "huevos"},
        {"leche", "pañales", "cerveza", "refresco"},
        {"pan", "leche", "pañales", "cerveza"},
        {"pan", "leche", "pañales", "refresco"},
    ]
    print(support(T, {"pan", "leche"}))        # 0.6
    print(support(T, {"cerveza", "pañales"}))  # 0.6
    print(apriori(T, min_support=0.6, verbose=True))

    # ---------- Groceries ----------
    transactions = load_transactions("data/groceries.csv")
    print(f"Transacciones: {len(transactions)}")
    frequent = apriori(transactions, min_support=0.02, verbose=True)
    print(frequent.head(15))
    plot_itemsets(frequent, top_n=15)

    # Solo itemsets de 2 o más productos
    pares = frequent[frequent["itemsets"].apply(len) >= 2]
    plot_itemsets(pares, top_n=10)
