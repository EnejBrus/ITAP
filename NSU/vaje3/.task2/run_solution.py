"""Execute task 2 separately so the open notebook and its kernel stay intact."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parent.parent
work = root / '.task2'
original = nbformat.read(root / 'vaje-3-RNN.ipynb', as_version=4)
# Only the imports, sequence generation, baselines, and model definitions
# are needed. Do not rerun CNN training or the old demonstration training.
indices = [1, 21, 23, 25]
notebook = nbformat.v4.new_notebook(metadata=original.metadata)
for index in indices:
    notebook.cells.append(nbformat.v4.new_code_cell(original.cells[index].source))
for part in ('21', '22', '23'):
    source = (work / f'solution_{part}.py').read_text(encoding='utf-8')
    notebook.cells.append(nbformat.v4.new_code_cell(source))

client = NotebookClient(notebook, timeout=1200, kernel_name='itap26',
                        resources={'metadata': {'path': str(root)}})
with client.setup_kernel():
    for index, cell in enumerate(notebook.cells):
        print(f'Running cell {index + 1}/{len(notebook.cells)}', flush=True)
        try:
            client.execute_cell(cell, index)
        finally:
            # Preserve completed outputs even if a later computation fails.
            nbformat.write(notebook, work / 'executed_task2.ipynb')
        for output in cell.get('outputs', []):
            if output.output_type == 'stream':
                print(output.text, end='', flush=True)
        print(f'Finished cell {index + 1}', flush=True)
print('All task 2 cells completed successfully.', flush=True)
