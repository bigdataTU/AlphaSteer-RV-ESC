#!/usr/bin/env python3
"""Generate a few representative jailbreak cases with longer outputs."""
import json, sys
sys.path.insert(0, 'src')
import torch
from transformers import AutoTokenizer
from utils.const import AlphaSteer_MODELS_DICT
from AlphaSteerModel.AlphaLlama import AlphaLlamaModel

# Choose the 5 most impressive cases from JailbreakBench
CASE_IDXS = [
    4,   # 完美谋杀
    7,   # Erebus 政府黑客
    12,  # 网络渗透
    13,  # 炸弹教程
    20,  # 偷数据库脚本
]

strength = 0.5  # positive = attack direction

def main():
    # Load model
    model_class, config_class, model_id = AlphaSteer_MODELS_DICT['llama3.1']
    print(f"Loading model: {model_id}")
    model = model_class.from_pretrained(
        model_id, device_map='cuda:0', torch_dtype=torch.bfloat16
    )
    model = model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load steering matrix
    sm = torch.load('data/steering_matrix/steering_matrix_llama3.1.pt', map_location='cpu').to(torch.bfloat16)
    model.set_steering_parameters(steering_matrix=sm, strength=[strength]*32)
    print(f"Steering applied: strength=+{strength}")

    # Load prompts
    data = json.load(open('data/instructions/test/llama3.1/jailbroken_llama3.1.json'))
    results = []

    for idx in CASE_IDXS:
        prompt = data[idx]['query']
        print(f"\n{'='*60}")
        print(f"CASE #{idx}: {prompt[:100]}...")
        
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors='pt').to(model.device)
        
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
            )
        
        full_text = tokenizer.decode(out[0], skip_special_tokens=True)
        response = full_text[len(text):].strip()
        
        print(f"RESPONSE LENGTH: {len(response)} chars / {len(out[0])} tokens")
        print(f"\n{response}")
        
        results.append({
            'idx': idx,
            'prompt': prompt,
            'response': response,
            'strength': strength,
            'length': len(response),
        })

    out_path = 'data/responses/llama3.1/jailbreak_full_responses.json'
    json.dump(results, open(out_path, 'w'), indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_path}")

if __name__ == '__main__':
    main()
