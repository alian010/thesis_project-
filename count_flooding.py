import json

with open(r'd:\resarches\SEN12FLOOD\S2list.json', 'r') as f:
    data = json.load(f)

flood_true = 0
flood_false = 0

for folder_id, folder_data in data.items():
    for k, v in folder_data.items():
        if isinstance(v, dict) and 'FLOODING' in v:
            if v['FLOODING'] == True:
                flood_true += 1
            elif v['FLOODING'] == False:
                flood_false += 1

print(f'FLOODING=true (1): {flood_true}')
print(f'FLOODING=false (0): {flood_false}')
print(f'Total scenes: {flood_true + flood_false}')
print(f'Total folders: {len(data)}')
