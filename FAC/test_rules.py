"""Focused transition and driver tests on small closed or blocked terms."""
from pathlib import Path
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tempfile
import unittest
from unittest.mock import patch
import hpc as h
import simulator as s

Z=h.Inaction()
def pref(action,k=Z):
    return h.PrefixProcess(action,k)
def send(ch,k=Z):
    return pref(h.Output(h.OutChannel(ch)),k)
def recv(ch,k=Z):
    return pref(h.Input(h.InChannel(ch)),k)
def clock(bound='x<1',deriv='1'):
    return pref(h.Continuous(h.ODE(['0'],['x'],[deriv],bound,[],['y'])))
def step(*parts):
    return s.apply_reduction_rules(h.Parallel(list(parts)))
def execute(term,**limits):
    return s.simulate_block(s.Block([s.define_component('System',term)]),**limits)

class RuleTests(unittest.TestCase):
    def setUp(self):
        # Keep logs isolated without changing the working directory on Windows.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for attr in ('EVENTS_FILE', 'TRACE_FILE', 'STEP_FILE'):
            log = patch.object(s, attr, str(Path(folder.name) / (attr + '.txt')))
            log.start()
            self.addCleanup(log.stop)
        s.global_env.clear()
        s.alias_map.clear()
        s.reset_log_files()

    def test_tau_competes(self):
        choice=h.Sum([pref(h.Tau(),send('win')),send('lose')])
        ok,next_term,msg=step(choice,recv('lose'))
        self.assertTrue(ok)
        self.assertIn('[Tau]',msg)
        self.assertIn('win',str(next_term))
        self.assertFalse(s.apply_reduction_rules(next_term)[0])

    def test_pass_discards_other_true_guard(self):
        choice=h.Sum([pref(h.Guard('1==1'),send('win')),pref(h.Guard('1==1'),send('lose'))])
        self.assertEqual(str(step(choice)[1]),str(send('win')))

    def test_false_guard_does_not_reduce(self):
        self.assertFalse(step(h.Sum([pref(h.Guard('1>2')),recv('x')]))[0])

    def test_no_self_communication(self):
        self.assertFalse(step(h.Sum([recv('x'),send('x')]))[0])

    def test_rematch_after_comm(self):
        ok,result,log=step(h.Sum([send('x'),send('y')]),recv('x'),recv('y'))
        self.assertIn('[Comm]',log)
        self.assertEqual(str(result),str(recv('y')))

    def test_zeno_budget(self):
        cycle=h.Parallel([send('c'),h.Replication(recv('c',send('c')))])
        self.assertEqual(execute(cycle,max_instant=4),('InstantLimit',4,0.))
        self.assertEqual(execute(cycle,max_steps=3),('StepLimit',3,0.))

    def test_blocked(self):
        self.assertEqual(execute(recv('c')),('Blocked',0,0.))

    def test_stop_immediately(self):
        self.assertIn('[Stop]',step(clock('x<0'))[2])

    def test_synchronous_flow(self):
        other=pref(h.Continuous(h.ODE(['0'],['z'],['2'],'z<4',[],['w'])))
        proc,dt,_=s.apply_continuous_rules(h.Parallel([other,clock()]),0)
        self.assertAlmostEqual(dt,1.)
        self.assertAlmostEqual(float(proc.prefix.ode.e0[0]),2.)

    def test_error(self):
        self.assertEqual(execute(clock(deriv='missing'))[0],'IntegrationError')

    def test_tau_chain(self):
        self.assertEqual(execute(pref(h.Tau(),pref(h.Tau()))),('Quiescent',2,0.))

if __name__=='__main__':
    unittest.main(verbosity=2)
