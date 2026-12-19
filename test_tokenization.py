"""
Test script to verify BOS token is correctly added during tokenization
"""
from transformers import GPT2Tokenizer

# Initialize tokenizer
tokenizer = GPT2Tokenizer.from_pretrained('gpt2-medium')
tokenizer.pad_token = tokenizer.eos_token

# Set BOS token (GPT2 doesn't have one by default)
if tokenizer.bos_token is None:
    tokenizer.bos_token = tokenizer.eos_token
    tokenizer.bos_token_id = tokenizer.eos_token_id

print("=" * 60)
print("TOKENIZER CONFIGURATION")
print("=" * 60)
print(f"BOS token: '{tokenizer.bos_token}' (ID: {tokenizer.bos_token_id})")
print(f"EOS token: '{tokenizer.eos_token}' (ID: {tokenizer.eos_token_id})")
print(f"PAD token: '{tokenizer.pad_token}' (ID: {tokenizer.pad_token_id})")

# Test caption
test_caption = "Casually dressed man standing in the park"

print("\n" + "=" * 60)
print("WITHOUT BOS TOKEN (OLD METHOD - BROKEN)")
print("=" * 60)
encoded_old = tokenizer(test_caption, return_tensors='pt')
decoded_old = tokenizer.decode(encoded_old['input_ids'][0])
print(f"Original: {test_caption}")
print(f"Encoded IDs: {encoded_old['input_ids'][0].tolist()[:10]}...")
print(f"Decoded: {decoded_old}")

print("\n" + "=" * 60)
print("WITH BOS TOKEN (NEW METHOD - FIXED)")
print("=" * 60)
caption_with_bos = tokenizer.bos_token + test_caption
encoded_new = tokenizer(caption_with_bos, return_tensors='pt')
decoded_new = tokenizer.decode(encoded_new['input_ids'][0])
print(f"Original: {test_caption}")
print(f"With BOS: {caption_with_bos}")
print(f"Encoded IDs: {encoded_new['input_ids'][0].tolist()[:10]}...")
print(f"Decoded: {decoded_new}")

# Test batch processing
print("\n" + "=" * 60)
print("BATCH PROCESSING (AS IN TRAINING)")
print("=" * 60)
captions = [
    "Two young guys with shaggy hair look at their hands",
    "A child in a pink dress is climbing up stairs",
    "Someone in a blue shirt is standing on stair"
]

captions_with_bos = [tokenizer.bos_token + c for c in captions]
encoded_batch = tokenizer(captions_with_bos, padding=True, return_tensors='pt')

for i, cap in enumerate(captions):
    decoded = tokenizer.decode(encoded_batch['input_ids'][i], skip_special_tokens=False)
    print(f"\nCaption {i+1}:")
    print(f"  Original: {cap}")
    print(f"  Tokenized: {decoded}")
    print(f"  First 5 IDs: {encoded_batch['input_ids'][i][:5].tolist()}")
