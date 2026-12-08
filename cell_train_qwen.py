import gc, torch
for n in ("model", "tok"):
    if n in globals():
        del globals()[n]
gc.collect(); torch.cuda.empty_cache()
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

max_seq = 1024
model, tok = FastLanguageModel.from_pretrained("Qwen/Qwen3-1.7B", max_seq_length=max_seq, dtype=torch.float16, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0.05,
    use_gradient_checkpointing="unsloth", random_state=3407)

ds = load_dataset("json", data_files="/content/dataset_big.jsonl", split="train")

def to_text(ex):
    try:
        return {"text": tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False)}
    except Exception:
        return {"text": tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)}

ds = ds.map(to_text)
print("EJEMPLOS", len(ds))

common = dict(dataset_text_field="text", per_device_train_batch_size=1, gradient_accumulation_steps=4,
    warmup_ratio=0.03, num_train_epochs=2, learning_rate=2e-4, fp16=True, logging_steps=20,
    optim="adamw_8bit", weight_decay=0.01, lr_scheduler_type="linear", seed=3407,
    output_dir="/content/qwen_aida", save_strategy="steps", save_steps=100, report_to="none")
try:
    args = SFTConfig(max_length=max_seq, **common)
except TypeError:
    args = SFTConfig(max_seq_length=max_seq, **common)

trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds, args=args)
stats = trainer.train()
print("TRAIN DONE", stats)
model.save_pretrained("/content/qwen_aida_final")
tok.save_pretrained("/content/qwen_aida_final")
print("QWEN ADAPTER SAVED")
