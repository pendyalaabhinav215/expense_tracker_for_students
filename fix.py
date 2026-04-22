import os
dirs_to_check = ['c:\\Users\\ADMIN\\OneDrive\\Desktop\\P']
files_to_update = []
for root, _, files in os.walk(dirs_to_check[0]):
    for file in files:
        if file.endswith('.html') or file.endswith('.js') or file == 'app.py':
            files_to_update.append(os.path.join(root, file))

for path in files_to_update:
    try:
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        if '₹{' in content:
            content = content.replace('₹{', '${')
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f'Fixed {path}')
    except Exception as e:
        print(f'Error updating {path}: {e}')
