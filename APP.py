!pip install -q transformers accelerate bitsandbytes huggingface_hub
from huggingface_hub import notebook_login
notebook_login()
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline

model_id = "NousResearch/Hermes-2-Pro-Mistral-7B"


# Fix: load_in_4bit (with underscore) is the correct parameter name
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# Tokenizer aur Model load karna
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto"
)

# Text generation pipeline banana
deadpool_pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

print("💥 Deadpool ka dimaag load ho gaya hai, bhai!")

print("🔴 Deadpool: Oye bhai! Chat shuru kar, jo poochna hai pooch. Band karne ke liye bas 'exit' likh dena.\n")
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
    
    prompt = deadpool_pipe.tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    # Fix: Clean generation config dictionary to bypass default max_length lock
    gen_kwargs = {
        "max_new_tokens": 512,
        "do_sample": True,
        "temperature": 0.8,
        "top_p": 0.9,
        "pad_token_id": deadpool_pipe.tokenizer.eos_token_id
    }
    
    outputs = deadpool_pipe(prompt, **gen_kwargs)
    
    generated_text = outputs[0]["generated_text"]
    response = generated_text[len(prompt):].strip()
    
    # Custom cleaning for ugly pad tags if any remain
    import re
    response = re.sub(r'<pad\d+>', '', response)
    
    return response

while True:
    user_msg = input("You: ")  # <-- Yeh line loop ke andar honi zaroori thi!
    
    if user_msg.lower() == 'exit':
        print("🔴 Deadpool: Chal thik hai bhai, main chala chimichanga khane aur Logan ko pareshan karne. Bye!")
        break 
        
    if not user_msg.strip():
        continue
        
    response = talk_to_deadpool(user_msg)
    print(f"🔴 Deadpool: {response}\n")