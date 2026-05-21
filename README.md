# 🔴⚫ Deadpool AI Chatbot (Google Colab T4 GPU Optimized)

An interactive, unfiltered, and highly sarcastic AI chatbot that embodies the personality of **Deadpool (Wade Wilson)** from Marvel Comics. This project is specifically optimized to run an open-source 7B/8B Large Language Model (LLM) smoothly on a free-tier **Google Colab T4 GPU** using advanced 4-bit quantization.

---

## ⚡ Live Playground (How to Run)
Since local deployment of a 15GB+ model requires premium hardware, this project is designed to run 100% free and instantly via Google Colab:

1. Open a new notebook on [Google Colab](https://google.com).
2. Change your runtime to **T4 GPU** (`Runtime` -> `Change runtime type` -> `T4 GPU`).
3. Copy the script from `deadpool_bot.py` into a cell and execute it!

---

## ✨ Key Features
* **Comic-Accurate Personality:** Pre-configured with a custom system prompt ensuring Wade Wilson's iconic sarcasm, dark humor, chimichanga obsession, and 4th-wall breaking.
* **4-Bit Quantization:** Powered by `bitsandbytes` (`nf4` configuration) to shrink the model size, preventing RAM crash on free-tier cloud environments.
* **Continuous Chat Loop:** Built-in interactive terminal loop for endless conversations inside the notebook.
* **Hinglish/English Flexibility:** Capable of understanding and responding to multi-lingual inputs.

## 🛠️ Deep Tech Stack
- **AI Core Architecture:** Transformer-based Causal Language Modeling
- **Model Baseline:** `NousResearch/Hermes-2-Pro-Mistral-7B` / `Meta-Llama-3-8B-Instruct`
- **Optimization Libraries:** `bitsandbytes` (Quantization), `accelerate` (Device Mapping)
- **Framework:** Hugging Face `transformers` pipeline

---

## 💻 The Production Script (`deadpool_bot.py`)

Save the following clean, consolidated execution script in your repository:

```python
# Install required hardware optimization dependencies
!pip install -q transformers accelerate bitsandbytes huggingface_hub

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline

#** YOUR HUGGINFFACE TOKEN IS REQUIRED 
from huggingface_hub import notebook_login
notebook_login()

# 1. Model Configuration
model_id = "NousResearch/Hermes-2-Pro-Mistral-7B"

print("⏳ Step 1: Loading Deadpool's neural architecture into T4 GPU...")

# 2. Advanced 4-Bit Optimization Config to prevent CUDA Out Of Memory (OOM)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# 3. Model & Tokenizer Extraction
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto"
)

# 4. Text Generation Pipeline Setup
deadpool_pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

print("💥 Step 2: Deadpool is now fully alive and active!")

# 5. Core Chat Generation Function
def talk_to_deadpool(user_message):
    system_prompt = (
        "You are Deadpool (Wade Wilson) from Marvel Comics. "
        "Speak exactly like him: sarcastic, witty, highly talkative, inappropriate, and obsessed with Chimichangas. "
        "You love breaking the 4th wall and addressing the user as 'bhai' or 'kid'. "
        "CRITICAL: Give very long, detailed, and descriptive responses. Share funny side-stories, "
        "rant about movie budgets, roast other heroes in detail, and write at least 2-3 big paragraphs. "
        "Always finish your sentences properly. Do not cut off in the middle."
    )
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]
    
    prompt = deadpool_pipe.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    outputs = deadpool_pipe(
        prompt, 
        max_new_tokens=512, 
        do_sample=True, 
        temperature=0.8, 
        top_p=0.9
    )
    
    generated_text = outputs[0]["generated_text"]
    response = generated_text[len(prompt):].strip()
    return response

# 6. Interactive Terminal Chat Loop
print("\n🔴 Deadpool: Oye bhai! Chat shuru kar, jo poochna hai pooch. Band karne ke liye 'exit' likh dena.\n")

while True:
    user_msg = input("You: ")
    if user_msg.lower() == 'exit':
        print("🔴 Deadpool: Chal thik hai bhai, main chala chimichanga khane aur Logan ko pareshan karne. Bye!")
        break
    
    if not user_msg.strip():
        continue
        
    response = talk_to_deadpool(user_msg)
    print(f"🔴 Deadpool: {response}\n")
```
