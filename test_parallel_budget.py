import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

G = 2**30


class ParallelBudget(unittest.TestCase):
    def fit(self, size, *, pressure='ok', soft=208, hard=225, live=72, tracked=70, guard=True):
        path = Path(__file__).parent / 'omlx/engine_pool.py'
        tree = ast.parse(path.read_text())
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_parallel_cold_fits')
        ns = dict(mx=SimpleNamespace(get_active_memory=lambda: live*G), _settled_phys_footprint=lambda: 65*G)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), ns)
        pool = SimpleNamespace(_process_memory_enforcer=SimpleNamespace(get_pressure_level=lambda: pressure) if guard else None,
                               _admission_soft_target=lambda: soft*G, _current_ceiling=lambda: hard*G, _current_model_memory=tracked*G)
        return ns[fn.name](pool, size*G)

    def test_qwen_fits(self):
        self.assertTrue(self.fit(48))

    def test_reserve_and_soft_ceiling(self):
        self.assertTrue(self.fit(128))
        self.assertFalse(self.fit(129))

    def test_tracked_and_hard_ceiling(self):
        self.assertFalse(self.fit(48, tracked=160))
        self.assertFalse(self.fit(48, hard=125))

    def test_fail_closed(self):
        self.assertFalse(self.fit(48, pressure='soft'))
        self.assertFalse(self.fit(48, guard=False))
        self.assertFalse(self.fit(48, soft=0))
        self.assertFalse(self.fit(0))
