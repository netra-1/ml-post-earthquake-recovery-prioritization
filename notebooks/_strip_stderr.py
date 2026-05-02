import nbformat, sys
path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
fixed = 0
for c in nb.cells:
    if c.cell_type != 'code':
        continue
    has_error = any(o.get('output_type') == 'error' for o in c.outputs)
    if not has_error:
        new_outputs = [o for o in c.outputs
                       if not (o.get('output_type') == 'stream' and o.get('name') == 'stderr')]
        if len(new_outputs) != len(c.outputs):
            fixed += 1
            c.outputs = new_outputs
nbformat.write(nb, path)
print(f'Stripped cosmetic stderr from {fixed} cells')
