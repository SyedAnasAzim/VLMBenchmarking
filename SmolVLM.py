import time
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText


model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"

times = {}


# ============================================================
# 1. LOAD PROCESSOR
# ============================================================

start = time.perf_counter()

processor = AutoProcessor.from_pretrained(model_id)

times["Processor loading"] = time.perf_counter() - start


# ============================================================
# 2. LOAD MODEL
# ============================================================

start = time.perf_counter()

model = AutoModelForImageTextToText.from_pretrained(
    model_id
)

model.generation_config.pad_token_id = processor.tokenizer.pad_token_id

times["Model loading"] = time.perf_counter() - start


# ============================================================
# 3. LOAD IMAGE
# ============================================================

start = time.perf_counter()

image = Image.open("test.jpg").convert("RGB")

times["Image loading"] = time.perf_counter() - start


# ============================================================
# 4. CREATE MESSAGE
# ============================================================

start = time.perf_counter()

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {
                "type": "text",
                "text": "Is this trash inorganic or organic? Just one word answer"
            }
        ]
    }
]

times["Message creation"] = time.perf_counter() - start


# ============================================================
# 5. CHAT TEMPLATE
# ============================================================

start = time.perf_counter()

prompt = processor.apply_chat_template(
    messages,
    add_generation_prompt=True
)

times["Chat template"] = time.perf_counter() - start


# ============================================================
# 6. PREPROCESSING
# ============================================================

start = time.perf_counter()

inputs = processor(
    text=prompt,
    images=[image],
    return_tensors="pt"
).to(model.device)

times["Preprocessing"] = time.perf_counter() - start


# ============================================================
# 7. GENERATION
# ============================================================

start = time.perf_counter()

outputs = model.generate(
    **inputs,
    max_new_tokens=100
)

times["Generation"] = time.perf_counter() - start


# ============================================================
# 8. DECODING
# ============================================================

start = time.perf_counter()

answer = processor.batch_decode(
    outputs,
    skip_special_tokens=True
)[0]

times["Output decoding"] = time.perf_counter() - start


# ============================================================
# PRINT RESULT
# ============================================================

print("\n========================================")
print("ANSWER")
print("========================================")

print(answer)


print("\n========================================")
print("TIMING")
print("========================================")

for step, duration in times.items():
    print(f"{step:<25} {duration:.4f} sec")


print("========================================")
print(
    f"Total measured:          "
    f"{sum(times.values()):.4f} sec"
)