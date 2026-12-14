import os
import time
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftConfig, PeftModel

VERSION = "v3-seed-aware"

ORG_NAME = "LABR-PEFT-Sent-Benchmark"
MODEL_NAME = "25-pct"
DATASET_NAME = "LABR-PEFT-Sent-Benchmark/BARD-train-25-pct"
SEED = [42, 123, 456, 789, 2024]    
DEFAULT_SEED = SEED[0]               

MAX_SEQUENCE_LEN = 384
NUM_LABELS = 2
LOCAL_DIR = "Trained_Models"         
METHODS = ["full_ft", "frozen_backbone", "lora", "dora", "ia3"]
BENCHMARK = "benchmark"
CHOICES = METHODS + [BENCHMARK]

ID2LABEL = {0: "Negative 😞 (سلبي)", 1: "Positive 😊 (إيجابي)"}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_cache = {}


def run_name(method: str, seed) -> str:

    if isinstance(seed, (list, tuple)):
        raise ValueError(f"seed لازم يكون رقم واحد مش قائمة: {seed}")
    return f"CAMeLBERT_{method}_{MODEL_NAME}_seed_{int(seed)}"


def resolve_source(method: str, seed) -> str:
    """يستخدم الموديل المحلي لو موجود، غير كده يحمّله من Hugging Face."""
    local_path = os.path.join(LOCAL_DIR, run_name(method, seed))
    if os.path.isdir(local_path):
        return local_path
    return f"{ORG_NAME}/{run_name(method, seed)}"


def load_model(method: str, seed):
    seed = int(seed)
    key = (method, seed)
    if key in _cache:
        return _cache[key]

    source = resolve_source(method, seed)
    tokenizer = AutoTokenizer.from_pretrained(source)

    try:
        peft_cfg = PeftConfig.from_pretrained(source)
        base = AutoModelForSequenceClassification.from_pretrained(
            peft_cfg.base_model_name_or_path, num_labels=NUM_LABELS
        )
        model = PeftModel.from_pretrained(base, source)
    except Exception:
        # full_ft و frozen_backbone: موديل كامل
        model = AutoModelForSequenceClassification.from_pretrained(source)

    model.to(DEVICE).eval()
    _cache[key] = (tokenizer, model)
    return tokenizer, model


@torch.no_grad()
def predict_one(text: str, method: str, seed):
    """بترجع (probs, زمن الاستدلال بالمللي ثانية) لطريقة واحدة."""
    tokenizer, model = load_model(method, seed)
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


def preload_models(methods=METHODS, seeds=(DEFAULT_SEED,)):
    """بتحمّل الموديلات مرة واحدة وقت تشغيل البرنامج، قبل ما أي review يتبعت.
    الافتراضي: الخمس طرق على الـ seed الافتراضي بس (عشان الذاكرة).
    باقي الـ seeds بتتحمّل أول مرة تختاريها."""
    total = len(methods) * len(seeds)
    print(f"⏳ جاري تحميل {total} موديل على {DEVICE} ...")
    loaded, failed = 0, {}
    for seed in seeds:
        for m in methods:
            try:
                t0 = time.perf_counter()
                load_model(m, seed)
                predict_one("اختبار", m, seed)  # warm-up
                loaded += 1
                print(f"  ✅ {m} | seed {seed} اتحمّل ({time.perf_counter() - t0:.1f}s)")
            except Exception as e:
                failed[(m, seed)] = str(e)
                print(f"  ❌ {m} | seed {seed} فشل التحميل: {e}")
    print(f"✔ خلص التحميل: {loaded}/{total} موديل جاهز.")
    return loaded, failed


HEADERS = ["Method", "Seed", "Prediction", "Confidence %", "Negative %", "Positive %", "Time (ms)"]


def classify(text: str, method: str, seed):
    if not text or not text.strip():
        return {}, "من فضلك اكتب review الأول.", []

    seed = int(seed)
    methods = METHODS if method == BENCHMARK else [method]
    rows, errors, results = [], [], {}

    for m in methods:
        try:
            probs, ms = predict_one(text, m, seed)
        except Exception as e:
            errors.append(f"{m} (seed {seed}): {e}")
            continue
        pred = max(range(len(probs)), key=lambda i: probs[i])
        results[m] = (probs, pred)
        rows.append([
            m,
            seed,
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
        msg = f"النتيجة: {ID2LABEL[pred]}  (الثقة: {probs[pred] * 100:.1f}%)  |  seed {seed}"
        return scores, msg, rows

    # ---- وضع benchmark: مقارنة الـ Confidence بين الطرق (على نفس الـ seed) ----
    n = len(results)
    avg = [sum(p[0][i] for p in results.values()) / n for i in range(NUM_LABELS)]
    scores = {ID2LABEL[i]: float(avg[i]) for i in range(NUM_LABELS)}

    votes = {i: sum(1 for _, pred in results.values() if pred == i) for i in range(NUM_LABELS)}
    majority = max(votes, key=votes.get)
    best_row = max(rows, key=lambda r: r[3])
    worst_row = min(rows, key=lambda r: r[3])

    msg = (
        f"Seed: {seed}\n"
        f"إجماع الطرق: {votes[majority]}/{n} اتفقوا على {ID2LABEL[majority]}\n"
        f"أعلى Confidence: {best_row[0]} ({best_row[3]}%)\n"
        f"أقل Confidence: {worst_row[0]} ({worst_row[3]}%)\n"
        f"متوسط الاحتمالات (الـ Label فوق) = متوسط كل الطرق"
    )
    if errors:
        msg += "\n⚠️ طرق فشل تحميلها: " + " | ".join(errors)

    rows.sort(key=lambda r: r[3], reverse=True)  # ترتيب تنازلي بالـ Confidence
    return scores, msg, rows


with gr.Blocks(title="Arabic Sentiment Classifier") as demo:
    gr.Markdown(
        "# تصنيف المراجعات العربية (Positive / Negative)\n"
        "اختاري طريقة معينة، أو **benchmark** لمقارنة الـ Confidence بين كل الطرق على نفس الـ review."
    )
    with gr.Row():
        method = gr.Dropdown(CHOICES, value="lora", label="طريقة الـ Fine-tuning")
        seed_dd = gr.Dropdown(SEED, value=DEFAULT_SEED, label="Seed")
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
    btn.click(classify, [text, method, seed_dd], outputs)
    text.submit(classify, [text, method, seed_dd], outputs)

    gr.Examples(
        examples=[
            ["الكتاب ممتاز وأسلوب الكاتب جميل جداً", "benchmark", DEFAULT_SEED],
            ["قصة مملة وسيئة ومضيعة للوقت", "benchmark", DEFAULT_SEED],
        ],
        inputs=[text, method, seed_dd],
    )

if __name__ == "__main__":
    # سطر للتأكد إن ده الملف الصح اللي شغّال
    print(f"▶ تشغيل {VERSION} من الملف: {os.path.abspath(__file__)}")
    preload_models()
    demo.launch()
