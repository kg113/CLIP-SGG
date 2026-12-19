from transformers import GPT2LMHeadModel

model = GPT2LMHeadModel.from_pretrained('gpt2-medium')
params = list(model.parameters())

print(f'Total parameters in GPT-2 Medium: {len(params)}\n')

print('First 14 parameters (TRAINABLE):')
for i in range(14):
    print(f'  [{i}] shape: {params[i].shape}')

print(f'\nMiddle parameters [{14}:{len(params)-14}] (FROZEN):')
print(f'  Total frozen: {len(params) - 28} parameters')

print('\nLast 14 parameters (TRAINABLE):')
for i in range(len(params)-14, len(params)):
    print(f'  [{i}] shape: {params[i].shape}')

print('\n' + '='*60)
print('Named parameters to understand layer structure:')
print('='*60)

for i, (name, param) in enumerate(model.named_parameters()):
    trainable = (i < 14) or (i >= len(params) - 14)
    status = 'TRAIN' if trainable else 'FROZEN'
    print(f'[{i:3d}] {status:6s} | {name:50s} | {str(param.shape):30s}')
