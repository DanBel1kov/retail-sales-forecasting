from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parent
names = sys.argv[1:] or ['01_analysis.ipynb', '02_forecasting.ipynb', '03_hierarchy.ipynb', '04_probabilistic.ipynb', '05_interpretation.ipynb']
for name in names:
    print(f'Выполняется {name}', flush=True)
    notebook = nbformat.read(root / name, as_version=4)
    client = NotebookClient(notebook, timeout=600, kernel_name='python3',
                            resources={'metadata': {'path': str(root)}})
    client.execute()
    nbformat.write(notebook, root / name)
    print(f'Готово: {name}', flush=True)
print('Выбранные ноутбуки выполнены без ошибок.', flush=True)
