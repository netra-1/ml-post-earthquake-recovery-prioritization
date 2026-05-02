"""Run each code cell of a notebook in-process via IPython.InteractiveShell
and inject the resulting stdout + plots back into the .ipynb as cell outputs.

Used because jupyter nbconvert --execute requires kernel ports, which are
blocked in the sandbox. IPython InteractiveShell runs in the same process
without any socket binding.
"""
import os, sys, io, base64, argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat

sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(__file__))

# Make our MPL cache writable in the sandbox
os.environ.setdefault('MPLCONFIGDIR', os.environ.get('TMPDIR', '/tmp') + '/mpl')

from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output


def run_and_populate(nb_path: str):
    nb = nbformat.read(nb_path, as_version=4)
    shell = InteractiveShell.instance()
    # Suppress IPython's "Out[N]: ..." auto-display of last expression.
    # We still capture plots via plt.get_fignums() below.
    shell.ast_node_interactivity = 'none'
    # Make sure figures don't pile up between cells by default
    shell.run_cell("import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt", store_history=False)

    code_cell_counter = 0
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != 'code':
            continue
        code_cell_counter += 1

        print(f'\n[cell {i+1} / code #{code_cell_counter}] running ...', flush=True)
        # Capture stdout/stderr emitted during the cell
        with capture_output() as cap:
            result = shell.run_cell(cell.source)

        outputs = []
        if cap.stdout:
            outputs.append(nbformat.v4.new_output(
                output_type='stream', name='stdout', text=cap.stdout))
        if cap.stderr:
            outputs.append(nbformat.v4.new_output(
                output_type='stream', name='stderr', text=cap.stderr))

        # Grab any figures created during the cell and embed as PNG
        for fig_num in plt.get_fignums():
            fig = plt.figure(fig_num)
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
            buf.seek(0)
            b64 = base64.b64encode(buf.read()).decode()
            outputs.append(nbformat.v4.new_output(
                output_type='display_data',
                data={'image/png': b64, 'text/plain': [f'<Figure size {fig.get_figwidth()*100:.0f}x{fig.get_figheight()*100:.0f}>']},
                metadata={},
            ))
            plt.close(fig)

        # If the last expression produced a result (like a DataFrame display),
        # IPython puts it in result.result
        if result.result is not None and result.success:
            try:
                repr_html = getattr(result.result, '_repr_html_', None)
                html = repr_html() if callable(repr_html) else None
                data = {'text/plain': [repr(result.result)]}
                if html:
                    data['text/html'] = html
                outputs.append(nbformat.v4.new_output(
                    output_type='execute_result',
                    data=data,
                    metadata={},
                    execution_count=code_cell_counter,
                ))
            except Exception:
                pass

        cell.outputs = outputs
        cell.execution_count = code_cell_counter

        if not result.success:
            err = result.error_in_exec
            print(f'  ERROR in cell: {err!r}')
            # Add error output too
            outputs.append(nbformat.v4.new_output(
                output_type='error',
                ename=type(err).__name__ if err else 'Error',
                evalue=str(err) if err else '',
                traceback=[str(err) if err else ''],
            ))
            cell.outputs = outputs
            break

        print(f'  OK ({len(outputs)} outputs)')

    nbformat.write(nb, nb_path)
    print(f'\nWrote outputs to {nb_path}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('notebook', help='.ipynb path')
    args = ap.parse_args()
    run_and_populate(args.notebook)
