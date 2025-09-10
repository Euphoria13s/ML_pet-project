# app.py Ч Sneaker Price Estimator (HF-ready, hidden diagnostics, CatBoost-aligned)
import os, fnmatch, pathlib
from typing import Optional, List, Union

# тише логи TF
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from PIL import Image
import gradio as gr

# ML
import faiss
import tensorflow as tf
from catboost import CatBoostRegressor, Pool

# ленивые импорты Keras
_efficientnet = None
_preprocess_input = None

ROOT = pathlib.Path(__file__).resolve().parent
DEBUG = os.environ.get("DEBUG", "0") == "1"

# ================== файловые утилиты ==================
def find_best_file(patterns: Union[str, List[str]], min_bytes: int = 64) -> Optional[pathlib.Path]:
    """Ќайти самый большой непустой файл по паттернам (обход 0B/LFS-пойнтеров)."""
    if isinstance(patterns, str):
        patterns = [patterns]
    candidates = []
    for dirpath, _, filenames in os.walk(ROOT):
        for fname in filenames:
            for pat in patterns:
                if fnmatch.fnmatch(fname, pat):
                    p = pathlib.Path(dirpath) / fname
                    try:
                        size = p.stat().st_size
                    except Exception:
                        size = 0
                    if size >= min_bytes:
                        candidates.append((size, p))
                    break
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]

def human_size(p: Optional[pathlib.Path]) -> str:
    try:
        return f"{p.stat().st_size} B" if p and p.exists() else "Ч"
    except Exception:
        return "Ч"

# ================== автопоиск артефактов ==================
CSV_PATH   = find_best_file(["listings.csv", "*listings*.csv"])
EMB_PATH   = find_best_file(["embeddings.npy", "*emb*/*.npy", "*emb*.npy"], min_bytes=128)
IDS_PATH   = find_best_file(["ids.npy", "*id*/*.npy", "*ids*.npy"], min_bytes=64)
MODEL_PATH = find_best_file(["price_model_catboost.cbm", "*catboost*.cbm", "*price*model*.cbm", "*.cbm"], min_bytes=128)

IMG_SIZE   = (224, 224)
K_DEFAULT  = 10

# ================== загрузка данных ==================
INIT_WARN: List[str] = []
DF = pd.DataFrame()
EMB = None
IDS = None
INDEX = None
META = pd.DataFrame()
MODEL: Optional[CatBoostRegressor] = None

try:
    # CSV
    if CSV_PATH is None:
        INIT_WARN.append("Ќе найден listings.csv")
    else:
        DF = pd.read_csv(CSV_PATH)
        if DF.shape[1] == 0:
            INIT_WARN.append(f"CSV пустой: {CSV_PATH}")

    # embeddings / ids
    if EMB_PATH is None:
        INIT_WARN.append("Ќе найден embeddings.npy")
    else:
        EMB = np.load(EMB_PATH)

    if IDS_PATH is None:
        INIT_WARN.append("Ќе найден ids.npy")
    else:
        IDS = np.load(IDS_PATH, allow_pickle=True)

    # индекс только если всЄ нужное на месте
    if EMB is not None and IDS is not None and DF.shape[1] > 0:
        try:
            IDS = IDS.astype(np.int64)
            DF["id"] = DF["id"].astype(np.int64)
        except Exception:
            IDS = IDS.astype(str)
            DF["id"] = DF["id"].astype(str)

        norms = np.linalg.norm(EMB, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        EMB = (EMB / norms).astype("float32")

        INDEX = faiss.IndexFlatIP(EMB.shape[1])
        INDEX.add(EMB)

        meta_cols = [c for c in ["brand","price","title","image_path","url"] if c in DF.columns]
        META = DF.set_index("id")[meta_cols]

    # модель (опционально)
    if MODEL_PATH is None:
        INIT_WARN.append("Ќе найдена модель CatBoost (.cbm) Ч будет baseline (взвешенна€ средн€€).")
    else:
        try:
            MODEL = CatBoostRegressor()
            MODEL.load_model(str(MODEL_PATH))
        except Exception as e:
            INIT_WARN.append(f"Ќе удалось загрузить модель: {type(e).__name__}: {e}")
            MODEL = None

except Exception as e:
    INIT_WARN.append(f"Init crash: {type(e).__name__}: {e}")

# ================== ленивый CNN ==================
def get_cnn():
    global _efficientnet, _preprocess_input
    if _efficientnet is None:
        from keras.applications.efficientnet import EfficientNetB0, preprocess_input
        _efficientnet = EfficientNetB0(include_top=False, pooling='avg', weights='imagenet')
        _preprocess_input = preprocess_input
    return _efficientnet, _preprocess_input

# ================== хелперы ==================
def _resolve_image_path(p: str) -> Optional[str]:
    if not isinstance(p, str) or not p:
        return None
    path = pathlib.Path(p)
    if path.is_absolute() and path.exists():
        return str(path)
    cand = ROOT / p
    if cand.exists():
        return str(cand)
    cand2 = ROOT / "images" / p
    if cand2.exists():
        return str(cand2)
    return None

def image_to_embedding(pil_image: Image.Image) -> np.ndarray:
    model_cnn, preprocess_input = get_cnn()
    img = pil_image.convert("RGB").resize(IMG_SIZE)
    x = np.array(img, dtype=np.float32)
    x = preprocess_input(x)
    x = np.expand_dims(x, 0)
    vec = model_cnn(x, training=False).numpy()[0]
    n = float(np.linalg.norm(vec))
    return (vec / n).astype("float32") if n > 0 else vec.astype("float32")

def get_neighbors(vec: np.ndarray, k: int):
    if INDEX is None or EMB is None or DF.shape[1] == 0:
        raise RuntimeError("»ндекс не инициализирован Ч нет embeddings/ids/csv.")
    sims, idxs = INDEX.search(vec[None, :], int(k))
    return sims[0], idxs[0]

# =========== сборка признаков (включа€ same_brand_* ) ===========
def build_features_from_neighbors(sims, idxs, brand_hint=None):
    neighbor_ids = IDS[idxs]
    neighbor_df = META.reindex(neighbor_ids)

    prices = neighbor_df["price"].values if "price" in neighbor_df.columns else np.array([])
    brands = neighbor_df["brand"].values if "brand" in neighbor_df.columns else np.array([])
    dists = 1.0 - sims

    # взвешенна€ средн€€ по схожести
    w = np.clip(sims, 0, None)
    w_sum = float(w.sum()) if len(w) else 0.0
    price_wmean = float((prices * w).sum() / w_sum) if w_sum > 1e-12 else np.nan

    # бренд дл€ same_brand_* (из ввода или мода среди соседей)
    if brand_hint is not None and len(str(brand_hint)) > 0:
        self_brand = str(brand_hint)
    else:
        if len(brands) > 0:
            vals, counts = np.unique(brands, return_counts=True)
            self_brand = vals[np.argmax(counts)]
        else:
            self_brand = "UNKNOWN"

    same_mask = (brands == self_brand) if len(brands) else np.array([], dtype=bool)

    feats = {
        "brand": self_brand,  # категориальный
        "k_neighbors": int(len(prices)),

        "nbr_price_mean": float(np.mean(prices)) if len(prices) else np.nan,
        "nbr_price_median": float(np.median(prices)) if len(prices) else np.nan,
        "nbr_price_min": float(np.min(prices)) if len(prices) else np.nan,
        "nbr_price_max": float(np.max(prices)) if len(prices) else np.nan,
        "nbr_price_std": float(np.std(prices)) if len(prices) else np.nan,
        "nbr_price_wmean": price_wmean,

        "sim_mean": float(np.mean(sims)) if len(sims) else np.nan,
        "sim_max": float(np.max(sims)) if len(sims) else np.nan,
        "sim_min": float(np.min(sims)) if len(sims) else np.nan,
        "sim_std": float(np.std(sims)) if len(sims) else np.nan,

        "dist_mean": float(np.mean(dists)) if len(dists) else np.nan,
        "dist_min": float(np.min(dists)) if len(dists) else np.nan,
        "dist_max": float(np.max(dists)) if len(dists) else np.nan,
        "dist_std": float(np.std(dists)) if len(dists) else np.nan,

        # ключевые фичи дл€ модели
        "same_brand_share": float(same_mask.mean()) if len(same_mask) else np.nan,
        "same_brand_avg_price": float(np.mean(prices[same_mask])) if len(prices) and same_mask.any() else np.nan,
        "diff_brand_avg_price": float(np.mean(prices[~same_mask])) if len(prices) and (~same_mask).any() else np.nan,
    }

    neighbors_table = neighbor_df.copy().reset_index().rename(columns={"index": "neighbor_id"})
    neighbors_table["similarity"] = sims
    neighbors_table["distance"] = 1.0 - sims
    return pd.DataFrame([feats]), neighbors_table

# ====== выравнивание фич под модель (имена и пор€док) ======
def align_features_to_model(X: pd.DataFrame):
    """
    - добавл€ем недостающие колонки с NaN,
    - оставл€ем только ожидаемые моделью,
    - возвращаем индексы категориальных (мин.: 'brand').
    """
    if MODEL is None or not hasattr(MODEL, "feature_names_") or MODEL.feature_names_ is None:
        cat_idxs = [X.columns.get_loc(c) for c in X.columns if c in ("brand",)]
        return X, cat_idxs

    expected = list(MODEL.feature_names_)
    for col in expected:
        if col not in X.columns:
            X[col] = np.nan
    X = X[expected]  # пор€док строго как у модели
    cat_idxs = [i for i, c in enumerate(expected) if c in ("brand",)]
    return X, cat_idxs

# ================== предсказание ==================
def predict_price(image, brand_text, k):
    try:
        if INDEX is None or EMB is None or DF.shape[1] == 0:
            return diagnostics_text(prefix="Init error:"), None, None, None

        if image is None:
            return "No image", None, None, None

        vec = image_to_embedding(image)
        sims, idxs = get_neighbors(vec, int(k))
        Xq, neighbors_table = build_features_from_neighbors(sims, idxs, brand_hint=brand_text)

        # baseline дл€ отображени€
        baseline = Xq.get("nbr_price_wmean", pd.Series([np.nan])).fillna(
            Xq.get("nbr_price_mean", pd.Series([np.nan]))
        ).values[0]

        # подогнать под сигнатуру модели
        Xq_aligned, cat_idxs = align_features_to_model(Xq)

        pred = baseline
        if MODEL is not None:
            pool = Pool(Xq_aligned, cat_features=cat_idxs)
            pred = float(MODEL.predict(pool)[0])

        # галере€
        gallery = []
        needed = {"image_path","brand","price"}
        if needed.issubset(neighbors_table.columns):
            for _, rown in neighbors_table.iterrows():
                pth = _resolve_image_path(rown.get("image_path",""))
                if pth:
                    label = f"{rown.get('brand','?')} | {rown.get('price','?')}"
                    gallery.append((pth, label))

        txt = f"Predicted price: {pred:.0f}" + ("" if MODEL is not None else " (baseline)")
        if MODEL is not None and np.isfinite(baseline):
            txt += f" | baseline: {baseline:.0f}"

        return txt, gallery, neighbors_table, Xq_aligned

    except Exception as e:
        return f"Error: {type(e).__name__}: {e}", None, None, None

# ================== диагностика ==================
def diagnostics_text(prefix="Diagnostics"):
    lines = [
        f"### {prefix}",
        f"- CSV_PATH:   {CSV_PATH} ({human_size(CSV_PATH)})",
        f"- EMB_PATH:   {EMB_PATH} ({human_size(EMB_PATH)})",
        f"- IDS_PATH:   {IDS_PATH} ({human_size(IDS_PATH)})",
        f"- MODEL_PATH: {MODEL_PATH} ({human_size(MODEL_PATH)})",
        f"- DF shape:   {tuple(DF.shape)}",
        f"- EMB shape:  {tuple(EMB.shape) if EMB is not None else 'Ч'}",
        f"- IDS len:    {len(IDS) if IDS is not None else 'Ч'}",
    ]
    if INIT_WARN:
        lines.append("\n**Warnings:**")
        for w in INIT_WARN:
            lines.append(f"- {w}")
    return "\n".join(lines)

# ================== UI ==================
with gr.Blocks(title="Sneaker Price Estimator", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# ?? Sneaker Price Estimator")

    # ƒиагностика скрыта по умолчанию и полностью невидима, если DEBUG=0
    with gr.Accordion("Diagnostics", open=False):
        gr.Markdown(diagnostics_text())

    with gr.Row():
        with gr.Column(scale=1):
            inp_img = gr.Image(type="pil", label="Upload image")
            inp_brand = gr.Textbox(label="Brand (optional)")
            inp_k = gr.Slider(3, 20, value=K_DEFAULT, step=1, label="K neighbors")
            btn = gr.Button("Predict price", variant="primary")
        with gr.Column(scale=2):
            out_gallery = gr.Gallery(
                label="Similar items", show_label=True, columns=4, rows=2, height=360
            )
            out_text = gr.Textbox(label="Result", lines=2)

    out_neighbors = gr.Dataframe(label="Neighbors table", interactive=False)
    out_feats = gr.Dataframe(label="Features used (aligned to model)", interactive=False)

    btn.click(
        fn=predict_price,
        inputs=[inp_img, inp_brand, inp_k],
        outputs=[out_text, out_gallery, out_neighbors, out_feats],
        scroll_to_output=True,
    )

if __name__ == "__main__":
    demo.launch()
