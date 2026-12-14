import os
import time
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftConfig, PeftModel
from huggingface_hub import try_to_load_from_cache

VERSION = "v4-seed42-cache-first"

ORG_NAME = "LABR-PEFT-Sent-Benchmark"
MODEL_NAME = "25-pct"
DATASET_NAME = "LABR-PEFT-Sent-Benchmark/BARD-train-25-pct"
SEED = 42

MAX_SEQUENCE_LEN = 384
NUM_LABELS = 2
LOCAL_DIR = "Trained_Models"

# Add your 6th and 7th method names here so all 7 models are checked/downloaded at startup
METHODS = [
    "full_ft",
    "frozen_backbone",
    "lora",
    "dora",
    "ia3",
    "qdora",  # <-- Replace with your 6th model method name
    "qlora",  # <-- Replace with your 7th model method name
]
BENCHMARK = "benchmark"
CHOICES = METHODS + [BENCHMARK]

ID2LABEL = {0: "Negative 😞 (سلبي)", 1: "Positive 😊 (إيجابي)"}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_cache = {}


def run_name(method: str) -> str:
    return f"CAMeLBERT_{method}_{MODEL_NAME}_seed_{SEED}"


def is_in_hf_cache(repo_id: str) -> bool:
    """Checks if the model/adapter config already exists in the local Hugging Face cache."""
    for filename in ("adapter_config.json", "config.json"):
        cached = try_to_load_from_cache(repo_id=repo_id, filename=filename)
        if isinstance(cached, str) and os.path.exists(cached):
            return True
    return False


def resolve_source(method: str) -> tuple[str, bool]:
    """
    Returns (source_path_or_repo_id, local_files_only).
    1. Checks LOCAL_DIR first.
    2. Checks Hugging Face local cache second.
    3. Otherwise prepares to download from Hugging Face Hub.
    """
    name = run_name(method)
    local_path = os.path.join(LOCAL_DIR, name)
    if os.path.isdir(local_path):
        return local_path, True

    repo_id = f"{ORG_NAME}/{name}"
    if is_in_hf_cache(repo_id):
        return repo_id, True

    return repo_id, False


def _load_from_source(source: str, local_only: bool):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
    try:
        peft_cfg = PeftConfig.from_pretrained(source, local_files_only=local_only)
        base = AutoModelForSequenceClassification.from_pretrained(
            peft_cfg.base_model_name_or_path,
            num_labels=NUM_LABELS,
            local_files_only=local_only,
        )
        model = PeftModel.from_pretrained(base, source, local_files_only=local_only)
    except Exception:
        # Full fine-tuned / frozen backbone model
        model = AutoModelForSequenceClassification.from_pretrained(
            source, local_files_only=local_only
        )
    return tokenizer, model


def load_model(method: str):
    if method in _cache:
        return _cache[method]

    source, local_only = resolve_source(method)

    try:
        tokenizer, model = _load_from_source(source, local_only=local_only)
    except Exception:
        # If cache was incomplete (e.g., adapter cached but base model wasn't), download missing files
        if local_only and not os.path.isdir(source):
            print(f"  ⬇️ إكمال تحميل الملفات الناقصة من Hugging Face لـ {method}...")
            tokenizer, model = _load_from_source(source, local_only=False)
        else:
            raise

    model.to(DEVICE).eval()
    _cache[method] = (tokenizer, model)
    return tokenizer, model


@torch.no_grad()
def predict_one(text: str, method: str):
    """Returns (probs, inference_time_ms) for a single method on SEED 42."""
    tokenizer, model = load_model(method)
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=MAX_SEQUENCE_LEN
    ).to(DEVICE)

    if DEVICE == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    logits = model(**inputs).logits
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000

    probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    return probs, elapsed_ms


def ensure_and_preload_models(methods=METHODS):
    """
    Checks all 7 models (seed 42) in the HF cache / local directory before launching the server.
    If cached, loads directly from cache; if not, downloads them first, then starts the server.
    """
    total = len(methods)
    print(f"🔍 فحص وتجهيز {total} موديل (Seed {SEED}) على {DEVICE} ...")
    loaded, failed = 0, {}

    for m in methods:
        source, in_cache = resolve_source(m)
        status = "موجود في الكاش (Cache) ⚡" if in_cache else "غير موجود في الكاش - جاري التحميل ⬇️"
        print(f"  • {m}: {status}")
        try:
            t0 = time.perf_counter()
            load_model(m)
            predict_one("اختبار", m)  # warm-up
            loaded += 1
            print(f"    ✅ {m} جاهز ({time.perf_counter() - t0:.1f}s)")
        except Exception as e:
            failed[m] = str(e)
            print(f"    ❌ {m} فشل: {e}")

    print(f"✔ اكتمل التجهيز: {loaded}/{total} موديل جاهز للتشغيل.")
    return loaded, failed


HEADERS = ["Method", "Seed", "Prediction", "Confidence %", "Negative %", "Positive %", "Time (ms)"]


def classify(text: str, method: str):
    if not text or not text.strip():
        return {}, "من فضلك اكتب review الأول.", []

    methods_to_run = METHODS if method == BENCHMARK else [method]
    rows, errors, results = [], [], {}

    for m in methods_to_run:
        try:
            probs, ms = predict_one(text, m)
        except Exception as e:
            errors.append(f"{m}: {e}")
            continue
        pred = max(range(len(probs)), key=lambda i: probs[i])
        results[m] = (probs, pred)
        rows.append([
            m,
            SEED,
            ID2LABEL[pred],
            round(probs[pred] * 100, 2),
            round(probs[0] * 100, 2),
            round(probs[1] * 100, 2),
            round(ms, 1),
        ])

    if not results:
        return {}, "تعذر تحميل الموديل: " + " | ".join(errors), []

    if method != BENCHMARK:
        probs, pred = results[method]
        scores = {ID2LABEL[i]: float(p) for i, p in enumerate(probs)}
        msg = f"النتيجة: {ID2LABEL[pred]}  (الثقة: {probs[pred] * 100:.1f}%)  |  seed {SEED}"
        return scores, msg, rows

    # ---- Benchmark mode: compare Confidence across all methods (seed 42) ----
    n = len(results)
    avg = [sum(p[0][i] for p in results.values()) / n for i in range(NUM_LABELS)]
    scores = {ID2LABEL[i]: float(avg[i]) for i in range(NUM_LABELS)}

    votes = {i: sum(1 for _, pred in results.values() if pred == i) for i in range(NUM_LABELS)}
    majority = max(votes, key=votes.get)
    best_row = max(rows, key=lambda r: r[3])
    worst_row = min(rows, key=lambda r: r[3])

    msg = (
        f"Seed: {SEED}\n"
        f"إجماع الطرق: {votes[majority]}/{n} اتفقوا على {ID2LABEL[majority]}\n"
        f"أعلى Confidence: {best_row[0]} ({best_row[3]}%)\n"
        f"أقل Confidence: {worst_row[0]} ({worst_row[3]}%)\n"
        f"متوسط الاحتمالات (الـ Label فوق) = متوسط كل الطرق"
    )
    if errors:
        msg += "\n⚠️ طرق فشل تحميلها: " + " | ".join(errors)

    rows.sort(key=lambda r: r[3], reverse=True)
    return scores, msg, rows


with gr.Blocks(title="Arabic Sentiment Classifier") as demo:
    gr.Markdown(
        f"# تصنيف المراجعات العربية (Positive / Negative) — Seed {SEED}\n"
        "اختاري طريقة معينة، أو **benchmark** لمقارنة الـ Confidence بين كل الطرق على نفس الـ review."
    )
    method = gr.Dropdown(CHOICES, value="lora", label="طريقة الـ Fine-tuning")
    text = gr.Textbox(
        lines=5,
        label="اكتب الـ Review هنا",
        placeholder="مثال: الكتاب ده رائع جداً وأنصح الكل بقراءته",
        rtl=True,
    )
    btn = gr.Button("صنّف", variant="primary")
    label_out = gr.Label(label="الاحتمالات")
    msg_out = gr.Textbox(label="النتيجة", interactive=False, lines=5)
    table_out = gr.Dataframe(headers=HEADERS, label="مقارنة الـ Confidence", interactive=False)

    outputs = [label_out, msg_out, table_out]
    btn.click(classify, [text, method], outputs)
    text.submit(classify, [text, method], outputs)

    gr.Examples(
        examples=[
            ["الكتاب ممتاز وأسلوب الكاتب جميل جداً", "benchmark"],
            ["قصة مملة وسيئة ومضيعة للوقت", "benchmark"],
        ],
        inputs=[text, method],
    )

if __name__ == "__main__":
    print(f"▶ تشغيل {VERSION} من الملف: {os.path.abspath(__file__)}")
    ensure_and_preload_models()
    demo.launch()
