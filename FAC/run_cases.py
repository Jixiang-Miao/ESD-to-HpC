"""Run the six train scenarios using the simulator at the repository root."""
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import csv
import re
import io
import contextlib
import tempfile
from pathlib import Path
import simulator as sim
from esd import parse_example, collect_role_variables, rename_conflicting_variables, ESD

BASE = Path(__file__).resolve().parent
OUT = BASE / 'results'
OUT.mkdir(exist_ok=True)
ROLES = ['Train','LeftSector','RightSector','Environment']


def controller(p,v,E):
    # One second prediction, using the prototype's 2 m reserve.
    for a in (1.,0.):
        if v+a <= 40+1e-9 and p+v+a/2+(v+a)**2/2+2 <= E:
            return a
    return -1.


def run(case):
    name = case.stem
    accept = name.startswith('accept')
    B,tb = (9000,245) if accept else (4000,120)
    b = dict(zero=0., plus=.1, minus=-.1)[name.split('_')[1]]
    with contextlib.redirect_stdout(io.StringIO()):
        root = parse_example(case.read_text(encoding='utf-8'))
        rename_conflicting_variables(root, collect_role_variables(root))
        model = sim.to_standard_form(ESD(root,ROLES).translate())
    (OUT/f'{name}.hpc.txt').write_text(str(model)+'\n', encoding='utf-8')
    sim.register_function('f',controller)
    sim.MAX_CONTINUOUS_STEP = 1.25
    sim.hidden_vars.clear()
    with tempfile.TemporaryDirectory() as d:
        sim.EVENTS_FILE,sim.STEP_FILE,sim.TRACE_FILE = [str(Path(d)/f) for f in ('events','steps','trace')]
        cause,steps,end = sim.simulate_block(model, max_steps=5000, max_instant=100)
        logs = Path(sim.EVENTS_FILE).read_text(encoding='utf-8').splitlines()
        lines = Path(sim.TRACE_FILE).read_text(encoding='utf-8').splitlines()
    events = [l for l in logs if l.startswith(('t=', 'Boundary [Stop]', '===','Integration error'))]
    (OUT/f'{name}.events.txt').write_text('\n'.join(events)+'\n', encoding='utf-8')
    print(name,cause,steps,end,flush=True)
    assert cause=='Quiescent', events[-4:]
    channels = []
    actuations = []
    for event in events:
        rule = re.match(r't=(\S+) Discrete reduction: Applied \[(\w+)\]',event)
        if not rule:
            continue
        t,kind = rule.groups()
        if kind=='Comm':
            ch = event.split('channel(')[1].split(')')[0].rstrip('̅')
            if ch in ('handover','yes','no','channels'):
                channels.append((float(t),ch))
                if ch=='channels':
                    assert 'message: p,v,a)' in event
        if kind=='Actuate':
            port = event.split('channel (')[1].split(')')[0]
            val = float(event.split('message: ')[1].split(')')[0])
            actuations.append((float(t),port,val))
    assert channels==[(120.,x) for x in (['handover','yes','channels'] if accept else ['handover','no'])]
    assert [(t,a) for t,port,a in actuations if port=='u']==[(tb,b)]
    assert [(t,port,a) for t,port,a in actuations if port!='u']==[
        (t,'a1' if accept and t>=120 else 'a', 1 if t<40 else 0 if t<tb else -1)
        for t in range(tb+1)]
    rows=[]
    for l in lines:
        if not l or l.startswith('#'):
            continue
        if l.startswith('global_time'):
            fields=l.split(',')
            continue
        row=dict(zip(fields,map(float,l.split(','))))
        t,p,v,a,u=[row[k] for k in ('global_time','p','v','a','u')]
        if t<=40:
            x,w=t*t/2,t
        elif t<=tb:
            x,w=800+40*(t-40),40
        else:
            h=t-tb
            x,w=B+40*h-(1-b)*h*h/2,40-(1-b)*h
        rows.append((t,p,v,a,u,abs(x-p),abs(w-v)))
    with (OUT/f'{name}.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.writer(file)
        writer.writerow(('time_s','position_m','speed_m_s','command_m_s2','disturbance_m_s2','abs_p_error_m','abs_v_error_m_s'))
        writer.writerows(rows)
    error=max(r[5] for r in rows)
    verror=max(r[6] for r in rows)
    final=rows[-1][1]
    assert error<3e-5 and verror<2e-6 and abs(end-tb-40/(1-b))<1e-7
    assert abs(final-B-800/(1-b))<2e-6 and abs(rows[-1][2])<1e-6
    return [name,b,tb,B,round(end,8),final,round(B+1000-final,6),error,verror,cause,steps]


if __name__=='__main__':
    results=[run(case) for case in sorted((BASE/'cases').glob('*.txt'))]
    assert len(results)==6
    with (OUT/'summary.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.writer(file)
        writer.writerow(['case','u_brake','brake_time_s','brake_position_m','stop_time_s','stop_position_m','margin_m','max_abs_p_error_m','max_abs_v_error_m_s','cause','steps'])
        writer.writerows(results)

