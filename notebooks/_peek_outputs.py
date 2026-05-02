import nbformat, sys, re
path = sys.argv[1]
patterns = sys.argv[2:] if len(sys.argv) > 2 else ['k=', 'silhouette', 'cluster', 'ARI', 'Dominant', 'Share', 'OOF', 'f1_macro']
nb = nbformat.read(path, as_version=4)
for i, c in enumerate(nb.cells):
    if c.cell_type != 'code' or not c.outputs:
        continue
    text = ''
    for o in c.outputs:
        if o.get('output_type') == 'stream':
            text += o.get('text', '')
    if any(p.lower() in text.lower() for p in patterns):
        print(f'--- Cell {i} ---')
        print(text[-1500:])
        print()
