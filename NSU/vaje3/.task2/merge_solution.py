"""Merge the executed solution while preserving every earlier cell exactly."""
from pathlib import Path
from copy import deepcopy
import argparse
import nbformat

parser = argparse.ArgumentParser()
parser.add_argument('--in-place', action='store_true',
                    help='Use only after the user has saved the open notebook.')
args = parser.parse_args()
root = Path(__file__).resolve().parent.parent
path = root / 'vaje-3-RNN.ipynb'
original = nbformat.read(path, as_version=4)
executed = nbformat.read(root / '.task2' / 'executed_task2.ipynb', as_version=4)
assert len(executed.cells) == 7
for cell in executed.cells:
    assert cell.execution_count is not None, 'Execution is not finished.'
    assert not any(o.output_type == 'error' for o in cell.outputs)

merged = deepcopy(original)
assert len(merged.cells) == 34, 'Notebook structure changed; inspect before merging.'
for target, source in zip((31, 32, 33), (4, 5, 6)):
    assert original.cells[target].source.lstrip().startswith(
        f'# 2.{target - 30}'
    ), 'Unexpected task cell; inspect before merging.'
    merged.cells[target].source = executed.cells[source].source
    merged.cells[target].outputs = deepcopy(executed.cells[source].outputs)
    merged.cells[target].execution_count = executed.cells[source].execution_count
    merged.cells[target].metadata = deepcopy(executed.cells[source].metadata)

assert merged.cells[:31] == original.cells[:31], 'Earlier cells must stay intact.'
nbformat.validate(merged)
if args.in_place:
    backup = root / '.task2' / 'notebook_before_merge.ipynb'
    backup.write_bytes(path.read_bytes())
    target = path
else:
    target = root / 'vaje-3-RNN-resitve.ipynb'

staged = root / '.task2' / 'merged_staged.ipynb'
nbformat.write(merged, staged)
staged.replace(target)
reread = nbformat.read(target, as_version=4)
assert reread.cells[:31] == original.cells[:31]
print('Saved:', target)
print('All 31 earlier cells, including their outputs, preserved exactly.')
for index in (31, 32, 33):
    cell = reread.cells[index]
    print(f'Task 2.{index - 30}: executed, {len(cell.outputs)} saved outputs.')
