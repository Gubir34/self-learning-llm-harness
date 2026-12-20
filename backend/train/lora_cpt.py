"""8 GB VRAM'de QLoRA ile sürekli ön eğitim (CPT) + soru-cevap karışımı.

Girdi: JSONL, her satır ya {"text": "..."} (ham metin, CPT) ya da {"messages": [...]} (sohbet).
Çıktı: PEFT adaptör klasörü; harness bunu convert_lora_to_gguf.py ile GGUF'a çevirip
llama-server'a `--lora` olarak verir (taban model değişmez, adaptör geri alınabilir).

8 GB ayarları: 4-bit taban, gradient checkpointing (unsloth), batch 1 + grad accumulation,
8-bit AdamW, bf16, packing. 4B model + 2048 seq ~6 GB; 8B model için --max-seq 1024 kullan.

Not: embed_tokens/lm_head eğitimi (tam CPT'de önerilir) 8 GB'a sığmadığı ve GGUF adaptör
dönüşümünü zorlaştırdığı için kapalı; sadece attention + MLP katmanlarına LoRA uygulanır.
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-seq", type=int, default=2048)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--epochs", type=float, default=1)
ap.add_argument("--grad-accum", type=int, default=8)
a = ap.parse_args()

from unsloth import FastLanguageModel  # noqa: E402  (unsloth, transformers'tan önce import edilmeli)
import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

model, tok = FastLanguageModel.from_pretrained(
    model_name=a.base, max_seq_length=a.max_seq, load_in_4bit=True, dtype=None)
model = FastLanguageModel.get_peft_model(
    model, r=a.r, lora_alpha=a.alpha, lora_dropout=0.0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=42)

rows = []
with open(a.data, encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        if "messages" in r:
            rows.append(tok.apply_chat_template(r["messages"], tokenize=False))
        else:
            rows.append(r["text"] + tok.eos_token)
ds = Dataset.from_dict({"text": rows})
print(f"{len(rows)} örnek, taban={a.base}")

cfg_kwargs = dict(
    dataset_text_field="text", packing=True,
    per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_accum,
    num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.05,
    optim="adamw_8bit", weight_decay=0.0, bf16=torch.cuda.is_bf16_supported(),
    fp16=not torch.cuda.is_bf16_supported(), logging_steps=5, save_strategy="no",
    output_dir=a.out + "_ckpt", report_to=[], seed=42)
try:
    sft_cfg = SFTConfig(max_length=a.max_seq, **cfg_kwargs)          # trl >= 0.20
except TypeError:
    sft_cfg = SFTConfig(max_seq_length=a.max_seq, **cfg_kwargs)      # eski trl

trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, args=sft_cfg)
stats = trainer.train()
print("eğitim bitti:", stats.metrics)
print(f"en yüksek VRAM: {torch.cuda.max_memory_reserved() / 2**30:.2f} GB")
model.save_pretrained(a.out)
tok.save_pretrained(a.out)
