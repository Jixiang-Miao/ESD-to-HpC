"""Generate the FAC handover figure directly from the six ESD cases."""
import argparse
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import numpy as np
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
results = base / 'results'
cases = [f'{reply}_{level}' for reply in ('accept', 'refuse')
         for level in ('minus', 'zero', 'plus')]


def ensure_results(refresh):
    runner = base / 'run_cases.py'
    inputs = [base / 'cases' / (name + '.txt') for name in cases]
    sources = [runner, *inputs, *(base.parent / name for name in
               ('simulator.py', 'esd.py', 'hpc.py', 'expr.py', 'standardize_process.py'))]
    outputs = [results / (name + '.csv') for name in [*cases, 'summary']]
    complete = all(path.is_file() and path.stat().st_size for path in outputs)
    if complete and not refresh:
        oldest = min(path.stat().st_mtime_ns for path in outputs)
        if not any(path.is_file() and path.stat().st_mtime_ns > oldest for path in sources):
            print('Using existing simulation results in', results)
            return

    missing = [str(path) for path in [runner, *inputs] if not path.is_file()]
    if missing:
        raise SystemExit('Missing case files or runner: ' + ', '.join(missing))
    print('Running six handover simulations before plotting...', flush=True)
    subprocess.run([sys.executable, str(runner)], check=True, cwd=base.parent)
    if not all(path.is_file() and path.stat().st_size for path in outputs):
        raise SystemExit('Incomplete simulation output. Check FAC/run_cases.py.')


@lru_cache(maxsize=None)
def data(case):
    return np.loadtxt(results / (case + '.csv'), delimiter=',', skiprows=1,
                      encoding='utf-8').T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh', action='store_true', help='Recompute all six trajectories.')
    ensure_results(parser.parse_args().refresh)
    (base / 'figures').mkdir(exist_ok=True)
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 9,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#536274',
        'text.color': '#172B40',
        'pdf.fonttype': 42,
    })
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.15,3.2),layout='constrained')
    blue,orange,green='#125585','#bb4c1d','#108175'
    for p in (ax,bx):
        p.set_axisbelow(True)
        p.grid(True,color='#e2e9ee',lw=.7)
        p.tick_params(length=3,color='#536274')
    for c,color,ls in [('accept',blue,'-'),('refuse',orange,'--')]:
        t,p,v,*_=data(c+'_zero')
        ax.plot(t,p/1000,color=color,ls=ls,lw=2)
        ax.scatter(t[-1],p[-1]/1000,color=color,s=24,zorder=4)
    ax.set(xlabel='Time from departure (s)',ylabel='Position (km)',xlim=(0,300),ylim=(0,10.6))
    ax.set_title('(a)  Handover outcomes without disturbance',loc='center',fontsize=10,pad=9,fontweight='bold')
    ax.scatter([120],[4],color='#172B40',s=20,zorder=5)
    ax.annotate('Request at 120 s',(120,4),(14,6.55),arrowprops=dict(arrowstyle='-',lw=.8))
    ax.text(150,9.55,f'Accepted   {data("accept_zero")[1,-1]/1000:.2f} km',color=blue)
    ax.text(154,3.65,f'Refused   {data("refuse_zero")[1,-1]/1000:.2f} km',color=orange)
    for c,color,ls,label in [('minus',green,':','−0.1'),('zero',blue,'-','0'),('plus',orange,'--','+0.1')]:
        t,p,v,*_=data('refuse_'+c)
        mask=t>=120
        bx.plot(t[mask]-120,5000-p[mask],color=color,ls=ls,lw=2,label=label)
        bx.scatter(t[-1]-120,5000-p[-1],s=22,color=color,zorder=4)
        bx.text(t[-1]-119,5000-p[-1]+(20 if c=='minus' else 0),f'{5000-p[-1]:.1f}',va='center',color=color)
    bx.legend(frameon=False,title='Disturbance (m/s²)',loc='upper right')
    bx.set(xlabel='Time since braking began (s)',ylabel='Distance to sector end (m)',xlim=(0,53),ylim=(0,1050))
    bx.set_title('(b)  Braking in either sector',loc='center',fontsize=10,pad=9,fontweight='bold')
    for ext in ['png','pdf']:
        path = base / 'figures' / ('handover.' + ext)
        fig.savefig(path, dpi=240)
        print('Saved', path)
    plt.close(fig)



if __name__ == '__main__':
    main()
