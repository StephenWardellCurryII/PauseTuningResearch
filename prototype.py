# === CELL 1 ===
# Pause-Tuning prototype specialized for Falcon-7B (4-bit QLoRA + LoRA)
# - Instruction-augmented pause tokens (Technique 2)
# - LoRA adapters (r=16, alpha=16)
# - Quantized (bitsandbytes 4-bit) loading
# - Lightweight for Colab: small dataset slice, short steps
# Author: generated for Colab run

FULL_RUN = False   # set True to scale up (needs more GPU/time)
HF_TOKEN = None    # optional: set your HuggingFace token to avoid rate limits
BASE_MODEL_ID = "tiiuae/falcon-7b"  # change if you want other Falcon variant
DATASET_ID = "wikitext"
DATASET_CONFIG = "wikitext-103-v1"
DATASET_SPLIT_SLICE = "validation[:0.8%]"  # tiny slice for Colab
PAUSE_TOKEN = "<PAUSE>"
INSTRUCTION_AFTER_PAUSE = "stop and absorb the information you have just read before continuing."

# Hyperparams (colab-friendly)
MAX_LENGTH = 256          # tokens per sample (smaller to save memory)
BATCH_SIZE = 1            # keep low to fit memory
GRAD_ACCUM = 4            # effective batch
NUM_STEPS = 60 if FULL_RUN else 8
LORA_R = 16
LORA_ALPHA = 16
LEARNING_RATE = 2e-4

print("Config:")
print("BASE_MODEL_ID:", BASE_MODEL_ID)
print("DATASET:", DATASET_ID, DATASET_CONFIG, DATASET_SPLIT_SLICE)
print("FULL_RUN:", FULL_RUN, "NUM_STEPS:", NUM_STEPS)

# === CELL 3 ===
# Imports and HF auth (optional)
import os, random, uuid, gc, time
from datasets import load_dataset
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model, PeftModel
from sentence_transformers import SentenceTransformer

if HF_TOKEN:
    os.environ["HUGGINGFACE_HUB_TOKEN"] = HF_TOKEN
# === CELL 4 ===
# Load a tiny slice of WikiText (text-only) as haystacks to keep this prototype light
print("Loading dataset slice...")
ds = load_dataset(DATASET_ID, DATASET_CONFIG, split=DATASET_SPLIT_SLICE)
print("Loaded dataset entries:", len(ds))
print("Example keys:", ds.column_names)
# === CELL 5 ===
# Utilities: build haystack, insert needle, create prompts (pause/no-pause)
def make_haystack_from_example(example, min_words=400):
    # try common text fields, fall back to raw string
    candidates = []
    for k in example:
        if isinstance(example[k], str) and len(example[k].split()) > 20:
            candidates.append(example[k])
    if not candidates:
        text = str(example)[:1000]
    else:
        text = "\n\n".join(candidates)
    # repeat to reach length
    words = text.split()
    while len(words) < min_words:
        words += words
    text = " ".join(words[:min_words])
    return text

def insert_random_needle(haystack, needle_text=None):
    if needle_text is None:
        needle_text = f"NEEDLE-{uuid.uuid4().hex[:8]}: The special fact is {uuid.uuid4().hex}."
    parts = haystack.split("\n\n")
    pos = random.randint(0, max(0, len(parts)-1))
    parts.insert(pos, needle_text)
    return "\n\n".join(parts), needle_text

PROMPT_TEMPLATE_NO_PAUSE = """Below is an instruction and a context.
### Instruction:
You are a helpful assistant. Answer the question using only the context.
### Context:
{context}
### Input:
{input}
### Response:
"""

PROMPT_TEMPLATE_PAUSE = """Below is an instruction and a context.
### Instruction:
You are a helpful assistant. The context contains {pause_token} tokens. After each {pause_token}, {instruction}. Answer the question using only the context.
### Context:
{context}
### Input:
{input}
### Response:
"""

# Build examples (very small)
random.seed(42)
examples = []
n_samples = 24 if FULL_RUN else 12
for i, ex in enumerate(ds.select(range(min(len(ds), n_samples)))):
    hay = make_haystack_from_example(ex, min_words=500)
    hay_with_needle, needle = insert_random_needle(hay)
    # pause variant: add PAUSE after each paragraph / block
    pause_parts = [p + " " + PAUSE_TOKEN for p in hay_with_needle.split("\n\n") if p.strip()]
    pause_hay = "\n\n".join(pause_parts)
    q = "Retrieve the needle sentence inserted in this context."
    prompt_no_pause = PROMPT_TEMPLATE_NO_PAUSE.format(context=hay_with_needle, input=q)
    prompt_pause = PROMPT_TEMPLATE_PAUSE.format(context=pause_hay, input=q, pause_token=PAUSE_TOKEN, instruction=INSTRUCTION_AFTER_PAUSE)
    examples.append({"prompt_no_pause": prompt_no_pause, "prompt_pause": prompt_pause, "needle": needle})
print(f"Built {len(examples)} examples (small prototype).")
# === CELL 6 ===
# Prepare tokenizer and ensure special tokens (PAUSE, pad)
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, use_fast=False, trust_remote_code=True)

# Add PAUSE token as a single token
if PAUSE_TOKEN not in tokenizer.get_vocab():
    tokenizer.add_special_tokens({"additional_special_tokens": [PAUSE_TOKEN]})
    print("Added PAUSE token:", PAUSE_TOKEN)

# Falcon tokenizers often have no pad_token; set pad_token = eos_token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Tokenizer pad_token_id:", tokenizer.pad_token_id)
# === CELL 7 ===
# BitsAndBytes 4-bit config (QLoRA style) - memory efficient for Colab
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

print("bnb_config prepared.")
# === CELL 8 ===
# Load Falcon in 4-bit for training (prepare for k-bit training), attach LoRA adapters
print("Loading Falcon base model in 4-bit (this may take a minute)...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    low_cpu_mem_usage=True
)
# resize embeddings to include PAUSE token if added
model.resize_token_embeddings(len(tokenizer))
# disable cache for training
model.config.use_cache = False

# Prepare for k-bit training and apply LoRA
model = prepare_model_for_kbit_training(model)

# Falcon-specific target modules for LoRA
target_modules = ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    target_modules=target_modules,
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
print("LoRA + model ready. Trainable params summary:")
# show trainable param count
def print_trainable_parameters(peft_model):
    trainable = 0
    total = 0
    for _, param in peft_model.named_parameters():
        num = param.numel()
        total += num
        if param.requires_grad:
            trainable += num
    print(f"Trainable params: {trainable} / {total} ({100*trainable/total:.4f}%)")
print_trainable_parameters(model)
# === CELL 9 ===
# Tokenization function for training examples (creates input_ids and labels)
def build_training_example(prompt: str, needle: str):
    # Put needle as the response (target) appended to prompt
    full = prompt + needle
    enc = tokenizer(full, truncation=True, max_length=MAX_LENGTH, padding="max_length", return_tensors="pt")
    prompt_enc = tokenizer(prompt, truncation=True, max_length=MAX_LENGTH, padding="max_length", return_tensors="pt")
    input_ids = enc["input_ids"][0]
    labels = input_ids.clone()
    # Mask prompt portion in labels (-100)
    prompt_len = prompt_enc["input_ids"].shape[1]
    labels[:prompt_len] = -100
    return {"input_ids": input_ids, "attention_mask": enc["attention_mask"][0], "labels": labels}

train_examples = [build_training_example(e["prompt_pause"], e["needle"]) for e in examples[:max(1, len(examples)//2)]]
val_examples   = [build_training_example(e["prompt_pause"], e["needle"]) for e in examples[max(1, len(examples)//2):]]

# Convert lists to torch tensors dataset-like
class SimpleTorchDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, idx): return self.items[idx]

train_dataset = SimpleTorchDataset(train_examples)
val_dataset   = SimpleTorchDataset(val_examples)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print("Train loader size:", len(train_loader), "Val loader size:", len(val_loader))
# === CELL 10 ===
# Memory optimizations
torch.cuda.empty_cache()
gc.collect()
# Enable gradient checkpointing to save memory (optional)
try:
    model.gradient_checkpointing_enable()
except Exception as e:
    print("gradient_checkpointing_enable() not supported:", e)

# Optimizer (only LoRA parameters are trainable)
optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
device = next(model.parameters()).device
print("Training device:", device)
# === CELL 11 ===
# Training loop (memory-conservative). Small #steps by default for Colab.
model.train()
global_step = 0
loss_accum = 0.0
optimizer.zero_grad()

for epoch in range(1):
    for batch in train_loader:
        # each batch element already tensors of size [MAX_LENGTH]
        batch = {k: b.to(device) for k, b in batch.items()}
        # forward + loss (use autocast for mixed precision if desired)
        with torch.cuda.amp.autocast():
            outputs = model(input_ids=batch["input_ids"].unsqueeze(0) if batch["input_ids"].dim()==1 else batch["input_ids"],
                            attention_mask=batch["attention_mask"].unsqueeze(0) if batch["attention_mask"].dim()==1 else batch["attention_mask"],
                            labels=batch["labels"].unsqueeze(0) if batch["labels"].dim()==1 else batch["labels"])
            loss = outputs.loss / GRAD_ACCUM
        loss.backward()
        loss_accum += float(loss.item())

        if (global_step + 1) % GRAD_ACCUM == 0:
            optimizer.step()
            optimizer.zero_grad()

        global_step += 1
        if global_step >= NUM_STEPS:
            break
    if global_step >= NUM_STEPS:
        break

print("Training finished. Steps:", global_step, "Avg loss:", loss_accum / max(1, global_step))
# Save only PEFT adapter (LoRA)
SAVE_DIR = "pause_lora_falcon"
model.save_pretrained(SAVE_DIR)
print("Saved PEFT adapter to", SAVE_DIR)
# === CELL 12 ===
# Free memory, reload base model and pause-tuned model separately for inference
print("Cleaning and reloading models for inference...")
del model
torch.cuda.empty_cache()
gc.collect()

# Load base model (4-bit)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    low_cpu_mem_usage=True
)
base_model.eval()
base_model.resize_token_embeddings(len(tokenizer))
base_model.config.use_cache = True

# Load pause-tuned model by attaching the saved adapter onto a new base instance
# (load another base model instance and wrap)
base_for_peft = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    low_cpu_mem_usage=True
)
pause_model = PeftModel.from_pretrained(base_for_peft, SAVE_DIR, device_map="auto")
pause_model.eval()

print("Base and pause-tuned models ready for inference.")
# === CELL 13 ===
# Inference utilities and evaluation (baseline vs pause-prompt vs pause-tuned)
embedder = SentenceTransformer('all-MiniLM-L6-v2')  # small & fast

def generate_answer(prompt, model, tokenizer, max_new_tokens=128):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(next(model.parameters()).device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=False
        )
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    # extract answer after the Response marker if present
    if "### Response:" in text:
        ans = text.split("### Response:")[-1].strip()
    else:
        # best-effort: return suffix beyond prompt
        ans = text[len(tokenizer.decode(inputs["input_ids"][0])):].strip() if text.startswith(tokenizer.decode(inputs["input_ids"][0])) else text
    return ans

def score_answer(pred, gold):
    a = embedder.encode(pred, convert_to_numpy=True)
    b = embedder.encode(gold, convert_to_numpy=True)
    sim = float(np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-9))
    if sim >= 0.95: return 10, sim
    if sim >= 0.85: return 7, sim
    if sim >= 0.7:  return 5, sim
    if sim >= 0.5:  return 3, sim
    return 1, sim

# Evaluate on small heldout
eval_examples = examples[-6:]
results = []
for ex in eval_examples:
    base_pred = generate_answer(ex["prompt_no_pause"], base_model, tokenizer)
    base_score, base_sim = score_answer(base_pred, ex["needle"])

    base_pause_pred = generate_answer(ex["prompt_pause"], base_model, tokenizer)
    base_pause_score, base_pause_sim = score_answer(base_pause_pred, ex["needle"])

    tuned_pred = generate_answer(ex["prompt_pause"], pause_model, tokenizer)
    tuned_score, tuned_sim = score_answer(tuned_pred, ex["needle"])

    results.append({
        "needle": ex["needle"],
        "base": (base_pred, base_score, base_sim),
        "base_pause_prompt": (base_pause_pred, base_pause_score, base_pause_sim),
        "pause_tuned": (tuned_pred, tuned_score, tuned_sim)
    })

# Print results compactly
for r in results:
    print("NEEDLE:", r["needle"])
    print("BASE no-pause score, sim:", r["base"][1], r["base"][2])
    print("BASE with pause-prompt score, sim:", r["base_pause_prompt"][1], r["base_pause_prompt"][2])
    print("PAUSE-TUNED with pause-prompt score, sim:", r["pause_tuned"][1], r["pause_tuned"][2])
    print("----")
# === CELL 14 ===
# Optional: attention visualization for a short prompt (small context only)
# Note: attention extraction with quantized models may be memory heavy; keep input short (<512 tokens)
def plot_attention_sample(prompt, model, tokenizer):
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(next(model.parameters()).device)
    with torch.no_grad():
        out = model(**enc, output_attentions=True, return_dict=True)
    # out.attentions is a list: layers x (batch, heads, seq, seq)
    attn = out.attentions[-1][0].mean(0).cpu().numpy()  # last layer, mean over heads
    agg = attn.sum(axis=0)  # attention mass per key position
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10,3))
    plt.plot(agg)
    plt.title("Aggregated attention (last layer, mean heads)")
    plt.show()

# Example call (short)
# plot_attention_sample(eval_examples[0]["prompt_pause"][:1200], pause_model, tokenizer)
