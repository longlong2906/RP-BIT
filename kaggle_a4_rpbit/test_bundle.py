"""Delivery and controller-rule tests of the Kaggle A4 held-out bundle; no planner is launched."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
import rp_bit_protocol as protocol
from kaggle_a4_rpbit import bootstrap, fairtime, package_notebook
from corridor_v4_execution import read


def check_spent(case, experiment):
    """A spent registration: its frozen sources are the blobs of its `spent` commit (checked where the history exists)."""
    import hashlib
    import subprocess
    case.assertTrue(experiment.get('spent'))
    if not (ROOT / '.git').exists():
        return  # the Kaggle payload carries no history; there the registration is checked on its config and phases
    for name, value in read(experiment['registration'])['source_sha256'].items():
        blob = subprocess.run(['git', 'show', f"{experiment['spent']}:{name}"], cwd=ROOT, capture_output=True, check=True).stdout
        case.assertEqual(hashlib.sha256(blob).hexdigest(), value, name)


class NotebookTests(unittest.TestCase):
    def test_fairtime_notebook(self):
        notebook = package_notebook.create_notebook('payload.b64', 'b' * 64, package_notebook.PROFILES['fairtime'])
        code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        for index, source in enumerate(code):
            compile(source, f'cell{index}', 'exec')
        self.assertIn('map seeds 71001-71010', code[1])
        self.assertIn("'kaggle_a4_rpbit.fairtime'", code[2])
        self.assertIn("reports/heldout_fairtime/REPORT.md", code[2])
        self.assertNotIn('CONTROLLER_MODULE', code[2])
        self.assertIn('500 lượt', ''.join(notebook['cells'][0]['source']))

    def test_selfstop_notebook(self):
        notebook = package_notebook.create_notebook('payload.b64', 'c' * 64, package_notebook.PROFILES['selfstop'])
        code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        for index, source in enumerate(code):
            compile(source, f'cell{index}', 'exec')
        self.assertIn('map seeds 81001-81010', code[1])
        self.assertIn("'kaggle_a4_rpbit.selfstop'", code[2])
        self.assertIn("reports/heldout_selfstop/REPORT.md", code[2])
        intro = ''.join(notebook['cells'][0]['source'])
        self.assertIn('500 lượt', intro)
        self.assertIn('4 000 vòng lặp', intro)

    def test_putn_notebook(self):
        notebook = package_notebook.create_notebook('payload.b64', 'd' * 64, package_notebook.PROFILES['putn'])
        code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        for index, source in enumerate(code):
            compile(source, f'cell{index}', 'exec')
        self.assertIn('map seeds 101001-101010', code[1])
        self.assertIn("'kaggle_a4_rpbit.putn'", code[2])
        self.assertIn("reports/heldout_putn/REPORT.md", code[2])
        intro = ''.join(notebook['cells'][0]['source'])
        self.assertIn('1 000 lượt', intro)
        self.assertIn('10 s', intro)
        self.assertIn('34 nhóm CTest', intro)

    def test_a5_notebook(self):
        notebook = package_notebook.create_notebook('payload.b64', 'e' * 64, package_notebook.PROFILES['a5'])
        code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        for index, source in enumerate(code):
            compile(source, f'cell{index}', 'exec')
        self.assertIn('map seeds 111001-111010', code[1])
        self.assertIn("'kaggle_a4_rpbit.a5'", code[2])
        self.assertIn("reports/heldout_a5_kaggle/REPORT.md", code[2])
        intro = ''.join(notebook['cells'][0]['source'])
        for text in ('1 000 lượt', '20 s', '34 nhóm CTest', package_notebook.A5_REGISTRATION):
            self.assertIn(text, intro)

    def test_a5_10s_notebook(self):
        notebook = package_notebook.create_notebook('payload.b64', 'f' * 64, package_notebook.PROFILES['a5_10s'])
        code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        for index, source in enumerate(code):
            compile(source, f'cell{index}', 'exec')
        self.assertIn('map seeds 121001-121010', code[1])
        self.assertIn("'kaggle_a4_rpbit.a5_10s'", code[2])
        self.assertIn("reports/heldout_a5_10s/REPORT.md", code[2])
        intro = ''.join(notebook['cells'][0]['source'])
        for text in ('500 lượt', '10 s', '34 nhóm CTest', package_notebook.A5_10S_REGISTRATION):
            self.assertIn(text, intro)

    def test_a5_ablation_notebook(self):
        notebook = package_notebook.create_notebook('payload.b64', '0' * 64, package_notebook.PROFILES['a5_ablation'])
        code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        for index, source in enumerate(code):
            compile(source, f'cell{index}', 'exec')
        self.assertIn('map seeds 131001-131010', code[1])
        self.assertIn("'kaggle_a4_rpbit.a5_ablation'", code[2])
        self.assertIn("reports/heldout_a5_abl/REPORT.md", code[2])
        intro = ''.join(notebook['cells'][0]['source'])
        for text in ('2 550 lượt', '20 s', '34 nhóm CTest', 'A5_ABLATION.md', package_notebook.A5_ABLATION_REGISTRATION):
            self.assertIn(text, intro)

    def test_a5_putn_notebook(self):
        notebook = package_notebook.create_notebook('payload.b64', '1' * 64, package_notebook.PROFILES['a5_putn'])
        code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        for index, source in enumerate(code):
            compile(source, f'cell{index}', 'exec')
        self.assertIn('map seeds 141001-141010', code[1])
        self.assertIn("'kaggle_a4_rpbit.a5_putn'", code[2])
        self.assertIn("reports/heldout_a5_putn/REPORT.md", code[2])
        intro = ''.join(notebook['cells'][0]['source'])
        for text in ('1 000 lượt', '20 s', '37 nhóm CTest', 'A5_VERDICT.md', 'putn_slope35', 'putn_source',
                     package_notebook.A5_PUTN_REGISTRATION):
            self.assertIn(text, intro)

    def test_lattice_notebook(self):
        notebook = package_notebook.create_notebook('payload.b64', '2' * 64, package_notebook.PROFILES['lattice'])
        code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        for index, source in enumerate(code):
            compile(source, f'cell{index}', 'exec')
        self.assertIn('map seeds 151001-151010', code[1])
        self.assertIn("'kaggle_a4_rpbit.lattice'", code[2])
        self.assertIn("reports/heldout_lattice/REPORT.md", code[2])
        intro = ''.join(notebook['cells'][0]['source'])
        for text in ('1 000 lượt', '20 s', '36 nhóm CTest', 'LATTICE_VERDICT.md', 'lattice_c4_l33', 'lattice_safe_l33',
                     package_notebook.LATTICE_REGISTRATION):
            self.assertIn(text, intro)

    def test_ompl_notebook(self):
        notebook = package_notebook.create_notebook('payload.b64', '3' * 64, package_notebook.PROFILES['ompl'])
        code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        for index, source in enumerate(code):
            compile(source, f'cell{index}', 'exec')
        self.assertIn('map seeds 161001-161010', code[1])
        self.assertIn("'kaggle_a4_rpbit.ompl'", code[2])
        self.assertIn("reports/heldout_ompl/REPORT.md", code[2])
        intro = ''.join(notebook['cells'][0]['source'])
        for text in ('1 800 lượt', '20 s', '41 nhóm CTest', 'OMPL_VERDICT.md', 'ompl_ait_l33', 'sem_refine_l33',
                     'lattice_safe_l33', package_notebook.OMPL_REGISTRATION):
            self.assertIn(text, intro)
        self.assertNotIn('SESSION_ESTIMATE', intro)

    def test_a5_potential_notebook(self):
        notebook = package_notebook.create_notebook('payload.b64', '4' * 64, package_notebook.PROFILES['a5_potential'])
        code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        for index, source in enumerate(code):
            compile(source, f'cell{index}', 'exec')
        self.assertIn('map seeds 171001-171010', code[1])
        self.assertIn("'kaggle_a4_rpbit.a5_potential'", code[2])
        self.assertIn("reports/heldout_a5_pot/REPORT.md", code[2])
        intro = ''.join(notebook['cells'][0]['source'])
        for text in ('1 050 lượt', '20 s', '34 nhóm CTest', 'A5_POTENTIAL.md', 'a5_rpbit_l33_w4000_nopot',
                     'a4_rpbit_l33_m20_norefine', package_notebook.A5_POTENTIAL_REGISTRATION):
            self.assertIn(text, intro)
        self.assertNotIn('SESSION_ESTIMATE', intro)

    def test_cells_compile_and_carry_the_registered_identity(self):
        notebook = package_notebook.create_notebook('payload.b64', 'a' * 64)
        code = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        self.assertEqual(len(code), 4)
        for index, source in enumerate(code):
            compile(source, f'cell{index}', 'exec')
        # The embedded transport is the tested module, byte for byte.
        self.assertEqual(code[0], (ROOT / 'kaggle_pri_segment/transport.py').read_text(encoding='utf-8'))
        self.assertIn("PAYLOAD_SHA256 = '" + 'a' * 64 + "'", code[1])
        self.assertIn('ALLOW_HELDOUT = True', code[1])
        self.assertIn('RUNTIME_ROOTS = ' + repr(bootstrap.RUNTIME_ROOTS), code[1])
        self.assertIn("argv.append('--allow-heldout')", code[2])
        self.assertIn("'kaggle_a4_rpbit.bootstrap'", code[2])
        self.assertEqual(len({cell['id'] for cell in notebook['cells']}), len(notebook['cells']))


class PayloadTests(unittest.TestCase):
    REQUIRED = ('configs/a4_rpbitstar_v1_kaggle.json', 'configs/a4_rpbitstar_v1.json', 'tools/run_rp_bit.py',
                'tools/rp_bit_protocol.py', 'tools/analyze_rp_bit.py', 'tools/rp_bit_validation.py',
                'kaggle_a4_rpbit/bootstrap.py', 'kaggle_a4_rpbit/test_bundle.py', 'kaggle_pri_segment/transport.py',
                'kaggle_pri_pathsearch/bootstrap.py', 'logs/a4_rpbit_20261116/lock_manifest.json', 'src/RpBit.cpp',
                'include/terrain25d/RpBit.hpp', 'apps/RpBitWorker.inc', 'cmake/RpBitTargets.cmake', 'CMakeLists.txt',
                'tests/test_rp_bit_tooling.py', '.deps/uv-0.9.7-linux.whl', '.deps/ompl-1.7.0.tar.gz',
                # same-time run with the C++ SEM-RRT* port
                'configs/a4_rpbitstar_v1_fairtime_kaggle.json', 'kaggle_a4_rpbit/fairtime.py', 'tools/sem_cpp_equivalence.py',
                'tools/sem_native_cpp.py', 'tools/native_paper_worker.py', 'src/SemRrtStar.cpp', 'src/SemRrtStarC.cpp',
                'include/terrain25d/SemRrtStar.hpp', 'include/terrain25d/SemRrtStarC.h', 'cmake/SemCppTargets.cmake',
                'tests/test_sem_native_cpp.py', package_notebook.FAIRTIME_REGISTRATION,
                # both stop on convergence
                'configs/a4_rpbitstar_v1_selfstop_kaggle.json', 'kaggle_a4_rpbit/selfstop.py',
                package_notebook.SELFSTOP_REGISTRATION,
                # PUTN beside A4 and the self-stop SEM-RRT*
                'configs/a4_rpbitstar_v1_putn_kaggle.json', 'kaggle_a4_rpbit/putn.py', package_notebook.PUTN_REGISTRATION,
                'src/PutnStatic.cpp', 'include/terrain25d/PutnStatic.hpp', 'src/TerrainC.cpp', 'include/terrain25d/TerrainC.h',
                'tools/terrain_compare_bridge.py', 'tests/test_putn_paper.cpp', 'tests/test_putn_static.cpp',
                'tests/test_terrain_capi.py',
                # A5 beside A4 and the self-stop SEM-RRT*
                'configs/a4_rpbitstar_v1_a5_kaggle.json', 'kaggle_a4_rpbit/a5.py', package_notebook.A5_REGISTRATION,
                'src/RpBitA5.cpp', 'include/terrain25d/RpBitA5.hpp', 'apps/RpBitA5Worker.inc', 'cmake/RpBitA5Targets.cmake',
                'tools/rp_bit_a5_field.py', 'tools/analyze_rp_bit_a5.py', 'tests/integration/rp_bit_a5_tests.cpp',
                'tests/test_rp_bit_a5_worker.py', 'tests/unit/terrain_tests.cpp', 'docs/A5_RP_BITSTAR.md',
                # A5 against SEM-RRT* only, 10 s cap
                'configs/a4_rpbitstar_v1_a5_10s_kaggle.json', 'kaggle_a4_rpbit/a5_10s.py',
                package_notebook.A5_10S_REGISTRATION, 'tools/analyze_rp_bit_a5_sem.py',
                # A5 ablation: 2^4 factorial of C1-C4 beside SEM-RRT*
                'configs/a4_rpbitstar_v1_a5_ablation_kaggle.json', 'kaggle_a4_rpbit/a5_ablation.py',
                package_notebook.A5_ABLATION_REGISTRATION, 'tools/analyze_rp_bit_a5_ablation.py',
                # A5 against SEM-RRT* and PUTN, 20 s cap
                'configs/a4_rpbitstar_v1_a5_putn_kaggle.json', 'kaggle_a4_rpbit/a5_putn.py',
                package_notebook.A5_PUTN_REGISTRATION, 'tools/analyze_rp_bit_a5_putn.py',
                # lattice + rpRefine baseline beside RP-BIT* and SEM-RRT*
                'configs/a4_rpbitstar_v1_lattice_kaggle.json', 'kaggle_a4_rpbit/lattice.py', package_notebook.LATTICE_REGISTRATION,
                'src/RpLattice.cpp', 'include/terrain25d/RpLattice.hpp', 'apps/RpLatticeWorker.inc', 'cmake/RpLatticeTargets.cmake',
                'tests/integration/rp_lattice_tests.cpp', 'tests/test_rp_lattice_worker.py', 'tools/analyze_rp_bit_lattice.py',
                'tools/sem_exposure_validation.py', 'docs/RP_LATTICE_BASELINE.md',
                # OMPL baselines and SEM-RRT* + rpRefine beside RP-BIT*, with the two OMPL patches of the build
                'configs/a4_rpbitstar_v1_ompl_kaggle.json', 'kaggle_a4_rpbit/ompl.py', package_notebook.OMPL_REGISTRATION,
                'src/RpOmpl.cpp', 'include/terrain25d/RpOmpl.hpp', 'apps/RpOmplWorker.inc', 'cmake/RpOmplTargets.cmake',
                'tests/integration/rp_ompl_tests.cpp', 'tests/test_rp_ompl_worker.py', 'tools/analyze_rp_bit_ompl.py',
                'apps/RpRefineReplayWorker.inc', 'cmake/RpRefineReplayTargets.cmake', 'tests/test_rp_refine_replay_worker.py',
                'tests/integration/aitstar_patch_tests.cpp', 'tests/integration/ompl_tests.cpp',
                'patches/ompl-1.7.0-aitstar-paper-formulas.patch',
                'patches/ompl-1.7.0-rrtstar-admissible-terrain-heuristic.patch', 'tools/apply_aitstar_patch.py',
                'tools/apply_rrtstar_patch.py', 'tools/build_dependencies.py', 'docs/RP_OMPL_BASELINES.md',
                # the risk potential turned off on RP-BIT* and on the base configuration
                'configs/a4_rpbitstar_v1_a5_potential_kaggle.json', 'kaggle_a4_rpbit/a5_potential.py',
                package_notebook.A5_POTENTIAL_REGISTRATION, 'tools/analyze_rp_bit_a5_potential.py')

    def test_payload_holds_the_registered_sources_only(self):
        catalog = ROOT / '_bundle_catalog.json'
        if catalog.is_file():  # inside the extracted Kaggle payload: membership only, CTest may add files
            names = set(json.loads(catalog.read_text(encoding='utf-8'))['files'])
        else:  # the current delivery; the spent held-out delivery predates the C++ port
            names = {path.relative_to(ROOT).as_posix() for path in package_notebook.source_files(package_notebook.PROFILES['a5_potential'])}
        self.assertFalse(set(self.REQUIRED) - names)
        self.assertFalse([name for name in names if name.startswith(('results/', 'build', 'dist/', 'runs/'))])


class GateTests(unittest.TestCase):
    def setUp(self):
        self.config = protocol.load_config(protocol.KAGGLE_CONFIG)

    def write(self, folder, rows, *, collection='COMPLETE'):
        directory = Path(folder) / 'kaggle_gate'
        directory.mkdir(parents=True, exist_ok=True)
        entries = protocol.inventory(self.config, 'kaggle_gate')
        manifest = dict(entries=entries, sessions=[dict(collection_status=collection)], config_sha256='c', binary_sha256='b')
        (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        summary = dict(planned=len(entries), validated=len(rows), success=sum(r['success'] for r in rows),
                       correctness_failures=sum(bool(r['correctness_errors']) for r in rows), rows=rows)
        (directory / 'summary_full.json').write_text(json.dumps(summary), encoding='utf-8')
        return directory

    def rows(self):
        out = []
        for entry in protocol.inventory(self.config, 'kaggle_gate'):
            native = entry['method'] == protocol.NATIVE
            out.append(dict(trial_id=entry['trial_id'], method=entry['method'], success=True, correctness_errors=[],
                            iterations=7425 if native else None, solve_time_s=50. if native else 3.))
        return out

    def verdict(self, rows, **kwargs):
        with tempfile.TemporaryDirectory() as folder:
            return bootstrap.gate_verdict(self.write(folder, rows, **kwargs), self.config, 'kaggle_gate')

    def test_gate_rules(self):
        good = self.rows()
        self.assertEqual(len(good), 30)
        verdict = self.verdict(good)
        self.assertTrue(verdict['passed'], verdict['problems'])
        self.assertEqual((verdict['sem_work_iterations'], verdict['sem_iterations']), (7425, [7425] * 5))
        find = lambda rows, method: next(r for r in rows if r['method'] == method)
        tolerated = copy.deepcopy(good)
        find(tolerated, 'a3t_sem_exposure_l33')['success'] = False  # planner failures of baselines are results
        find(tolerated, protocol.NATIVE)['success'] = False
        self.assertTrue(self.verdict(tolerated)['passed'])
        for method, change in (('a4_rpbit_l33_m20', dict(success=False)), ('a4_rpbit_l33', dict(success=False)),
                               (protocol.NATIVE, dict(iterations=7000)), ('a3t_sem_exposure_l33', dict(correctness_errors=['x']))):
            rows = copy.deepcopy(good)
            find(rows, method).update(change)
            self.assertFalse(self.verdict(rows)['passed'], (method, change))
        self.assertFalse(self.verdict(good[:-1])['passed'])
        self.assertFalse(self.verdict(good, collection='DEADLINE')['passed'])


class ControllerTests(unittest.TestCase):
    def test_registered_constants_match_the_kaggle_config(self):
        config = protocol.load_config(protocol.KAGGLE_CONFIG)
        self.assertEqual(len(set(bootstrap.REQUIRED_CTEST)), 30)
        self.assertTrue(set(bootstrap.GATES) | {bootstrap.HELDOUT} <= set(config['phases']))
        deviation = {item['item']: item for item in bootstrap.DEVIATIONS}
        self.assertEqual(deviation['execution.cores']['kaggle'], config['execution']['cores'])
        phase = config['phases'][bootstrap.HELDOUT]
        self.assertIn(f"{phase['sem_work_iterations']} iterations", deviation['SEM-RRT* budget']['kaggle'])
        self.assertIn(f"{phase['sem_budget_cap_s']:g} s", deviation['SEM-RRT* budget']['kaggle'])
        self.assertEqual(len(protocol.inventory(config, bootstrap.HELDOUT)), 1500)

    def test_refuses_a_foreign_host_or_budget_before_any_side_effect(self):
        # Outside the Kaggle scratch repository the host check fails; inside it the budget check does.
        with self.assertRaises((RuntimeError, ValueError)):
            bootstrap.main(['--started-epoch', '0', '--session-seconds', '10'])
        with self.assertRaises((RuntimeError, ValueError)):
            fairtime.main(['--started-epoch', '0', '--session-seconds', '10'])
        with self.assertRaises((RuntimeError, ValueError)):
            fairtime.main(['--started-epoch', '0', '--session-seconds', '10'], experiment='selfstop')
        with self.assertRaises((RuntimeError, ValueError)):
            fairtime.main(['--started-epoch', '0', '--session-seconds', '10'], experiment='putn')
        with self.assertRaises((RuntimeError, ValueError)):
            fairtime.main(['--started-epoch', '0', '--session-seconds', '10'], experiment='a5_10s')
        with self.assertRaises((RuntimeError, ValueError)):
            fairtime.main(['--started-epoch', '0', '--session-seconds', '10'], experiment='a5_ablation')
        with self.assertRaises((RuntimeError, ValueError)):
            fairtime.main(['--started-epoch', '0', '--session-seconds', '10'], experiment='lattice')
        with self.assertRaises((RuntimeError, ValueError)):
            fairtime.main(['--started-epoch', '0', '--session-seconds', '10'], experiment='ompl')
        with self.assertRaises((RuntimeError, ValueError)):
            fairtime.main(['--started-epoch', '0', '--session-seconds', '10'], experiment='a5_potential')

    def test_a_spent_registration_is_never_run_again(self):
        import argparse
        spent = sorted(name for name, experiment in fairtime.EXPERIMENTS.items() if experiment.get('spent'))
        self.assertEqual(spent, ['a5', 'a5_10s', 'a5_ablation', 'a5_putn', 'lattice', 'ompl'])
        for name in spent:
            with self.assertRaisesRegex(ValueError, 'spent registration'):
                fairtime.pipeline(argparse.Namespace(experiment=name), *[None] * 7)


class FairtimeControllerTests(unittest.TestCase):
    def setUp(self):
        self.config = protocol.load_config(protocol.FAIRTIME_CONFIG)

    def test_registration_and_constants(self):
        registered = fairtime.check_registration(protocol.FAIRTIME_CONFIG, self.config)
        self.assertEqual(registered['planned_trials'], {'smoke_fairtime': 14, 'gate_fairtime': 10, 'heldout_fairtime': 500})
        self.assertEqual(len(set(fairtime.REQUIRED_CTEST)), 31)
        self.assertIn('NAME sem_native_cpp', (ROOT / 'cmake/SemCppTargets.cmake').read_text(encoding='utf-8'))
        gate = fairtime.IDENTITY_GATE
        self.assertIn(gate['phase'], fairtime.GATES)
        self.assertIn(self.config['phases'][gate['phase']]['planner_seeds'][0], gate['seeds'])
        self.assertIn(gate['core'], self.config['execution']['cores'])
        self.assertEqual(self.config['phases'][fairtime.HELDOUT]['primary_method'],
                         json.loads(bootstrap.LOCK.read_text(encoding='utf-8-sig'))['primary_method'])

    def test_a_changed_config_is_refused(self):
        changed = copy.deepcopy(self.config)
        changed['phases'][fairtime.HELDOUT]['planner_seeds'] = [716001]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            path.write_text(json.dumps(changed), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'differs from the registration'):
                fairtime.check_registration(path, changed)

    def test_gate_rules(self):
        entries = protocol.inventory(self.config, 'gate_fairtime')
        good = [dict(trial_id=e['trial_id'], method=e['method'], success=True, correctness_errors=[],
                     iterations=30000 if e['method'] == protocol.NATIVE else None, solve_time_s=20.) for e in entries]

        def verdict(rows):
            with tempfile.TemporaryDirectory() as folder:
                directory = Path(folder) / 'gate_fairtime'
                directory.mkdir()
                manifest = dict(entries=entries, sessions=[dict(collection_status='COMPLETE')], config_sha256='c', binary_sha256='b')
                (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                summary = dict(planned=len(entries), validated=len(rows), success=sum(r['success'] for r in rows),
                               correctness_failures=sum(bool(r['correctness_errors']) for r in rows), rows=rows)
                (directory / 'summary_full.json').write_text(json.dumps(summary), encoding='utf-8')
                return bootstrap.gate_verdict(directory, self.config, 'gate_fairtime')
        self.assertTrue(verdict(good)['passed'])
        for method, change, passed in ((protocol.NATIVE, dict(success=False), True),
                                       (protocol.NATIVE, dict(correctness_errors=['sem_engine_mismatch']), False),
                                       ('a4_rpbit_l33_m20', dict(success=False), False)):
            rows = copy.deepcopy(good)
            next(r for r in rows if r['method'] == method).update(change)
            self.assertEqual(verdict(rows)['passed'], passed, (method, change))


class SelfstopControllerTests(unittest.TestCase):
    """Same controller with the self-stop registration: SEM-RRT* (C++) also stops on convergence."""

    def setUp(self):
        self.experiment = fairtime.EXPERIMENTS['selfstop']
        self.config = protocol.load_config(protocol.SELFSTOP_CONFIG)

    def test_registration_and_constants(self):
        registered = fairtime.check_registration(protocol.SELFSTOP_CONFIG, self.config, self.experiment)
        self.assertEqual(registered['planned_trials'], {'smoke_selfstop': 14, 'gate_selfstop': 10, 'heldout_selfstop': 500})
        gate, heldout = self.experiment['identity_gate'], self.experiment['heldout']
        self.assertEqual({k: v for k, v in gate.items() if k != 'phase'}, {k: v for k, v in fairtime.IDENTITY_GATE.items() if k != 'phase'})
        self.assertIn(gate['phase'], self.experiment['gates'])
        self.assertIn(self.config['phases'][gate['phase']]['planner_seeds'][0], gate['seeds'])
        self.assertIn(gate['core'], self.config['execution']['cores'])
        self.assertEqual(self.config['phases'][heldout]['primary_method'],
                         json.loads(bootstrap.LOCK.read_text(encoding='utf-8-sig'))['primary_method'])
        self.assertEqual(self.config['methods'][protocol.NATIVE]['convergence_stop'],
                         dict(relative_eps=1e-3, window_iterations=4000))
        self.assertEqual(self.experiment['module'], package_notebook.PROFILES['selfstop']['module'])

    def test_a_changed_config_is_refused(self):
        changed = copy.deepcopy(self.config)
        changed['methods'][protocol.NATIVE]['convergence_stop']['window_iterations'] = 2000
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            path.write_text(json.dumps(changed), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'differs from the registration'):
                fairtime.check_registration(path, changed, self.experiment)

    def test_a_stop_rule_error_fails_the_gate(self):
        entries = protocol.inventory(self.config, 'gate_selfstop')
        good = [dict(trial_id=e['trial_id'], method=e['method'], success=True, correctness_errors=[],
                     iterations=9000 if e['method'] == protocol.NATIVE else None, solve_time_s=4.) for e in entries]
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / 'gate_selfstop'
            directory.mkdir()
            manifest = dict(entries=entries, sessions=[dict(collection_status='COMPLETE')], config_sha256='c', binary_sha256='b')
            (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            for rows, passed in ((good, True), ([dict(r, correctness_errors=['sem_convergence_inconsistent'])
                                                 if r['method'] == protocol.NATIVE else r for r in good], False)):
                summary = dict(planned=len(entries), validated=len(rows), success=sum(r['success'] for r in rows),
                               correctness_failures=sum(bool(r['correctness_errors']) for r in rows), rows=rows)
                (directory / 'summary_full.json').write_text(json.dumps(summary), encoding='utf-8')
                self.assertEqual(bootstrap.gate_verdict(directory, self.config, 'gate_selfstop')['passed'], passed)


class PutnControllerTests(unittest.TestCase):
    """Same controller with the PUTN registration: four methods, 10 s cap, validation on four cores."""

    def setUp(self):
        self.experiment = fairtime.EXPERIMENTS['putn']
        self.config = protocol.load_config(protocol.PUTN_KAGGLE_CONFIG)

    def test_registration_and_constants(self):
        registered = fairtime.check_registration(protocol.PUTN_KAGGLE_CONFIG, self.config, self.experiment)
        self.assertEqual(registered['planned_trials'], {'smoke_putn': 28, 'gate_putn': 20, 'heldout_putn': 1000})
        tests = self.experiment['ctest']
        self.assertEqual(len(set(tests)), 34)
        self.assertEqual(tests[:31], fairtime.REQUIRED_CTEST)
        for name, script in (('putn_paper', 'NativePaperTargets'), ('putn_static', 'TerrainCompareTargets'),
                             ('terrain_capi', 'TerrainCompareTargets')):
            self.assertIn(f'NAME {name} ', (ROOT / 'cmake' / (script + '.cmake')).read_text(encoding='utf-8'))
        gate, heldout = self.experiment['identity_gate'], self.experiment['heldout']
        self.assertEqual({k: v for k, v in gate.items() if k != 'phase'}, {k: v for k, v in fairtime.IDENTITY_GATE.items() if k != 'phase'})
        self.assertIn(gate['phase'], self.experiment['gates'])
        self.assertIn(self.config['phases'][gate['phase']]['planner_seeds'][0], gate['seeds'])
        execution = self.config['execution']
        self.assertEqual((execution['cores'], execution['validation_cores']), ([0], [0, 1, 2, 3]))
        self.assertIn(gate['core'], execution['cores'])
        self.assertEqual(self.config['phases'][heldout]['primary_method'],
                         json.loads(bootstrap.LOCK.read_text(encoding='utf-8-sig'))['primary_method'])
        self.assertEqual({phase['planning_budget_s'] for name, phase in self.config['phases'].items() if name != 'smoke_putn'}, {10.})
        self.assertEqual(self.config['methods'], protocol.load_config(protocol.PUTN_DEV_CONFIG)['methods'])
        self.assertEqual(self.experiment['module'], package_notebook.PROFILES['putn']['module'])

    def test_a_changed_config_is_refused(self):
        changed = copy.deepcopy(self.config)
        changed['methods']['putn_slope35']['tau_slope_cap_deg'] = 30.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            path.write_text(json.dumps(changed), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'differs from the registration'):
                fairtime.check_registration(path, changed, self.experiment)

    def test_gate_rules(self):
        entries = protocol.inventory(self.config, 'gate_putn')
        good = [dict(trial_id=e['trial_id'], method=e['method'], success=True, correctness_errors=[],
                     iterations=9000 if self.config['methods'][e['method']]['kind'] != 'rp_bit' else None, solve_time_s=4.)
                for e in entries]

        def verdict(rows):
            with tempfile.TemporaryDirectory() as folder:
                directory = Path(folder) / 'gate_putn'
                directory.mkdir()
                manifest = dict(entries=entries, sessions=[dict(collection_status='COMPLETE')], config_sha256='c', binary_sha256='b')
                (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                summary = dict(planned=len(entries), validated=len(rows), success=sum(r['success'] for r in rows),
                               correctness_failures=sum(bool(r['correctness_errors']) for r in rows), rows=rows)
                (directory / 'summary_full.json').write_text(json.dumps(summary), encoding='utf-8')
                return bootstrap.gate_verdict(directory, self.config, 'gate_putn')
        self.assertTrue(verdict(good)['passed'])
        # A PUTN planner failure is a result; a PUTN correctness error or an A4 failure stops the run.
        for method, change, passed in (('putn_source', dict(success=False), True),
                                       ('putn_slope35', dict(correctness_errors=['putn_convergence_inconsistent']), False),
                                       ('a4_rpbit_l33_m20', dict(success=False), False)):
            rows = copy.deepcopy(good)
            next(r for r in rows if r['method'] == method).update(change)
            self.assertEqual(verdict(rows)['passed'], passed, (method, change))


class A5ControllerTests(unittest.TestCase):
    """Same controller with the A5 registration: A5 primary, its C1 + C2 arm, A4 and SEM-RRT*, 20 s cap."""

    def setUp(self):
        self.experiment = fairtime.EXPERIMENTS['a5']
        self.config = protocol.load_config(protocol.A5_KAGGLE_CONFIG)

    def test_registration_and_constants(self):
        registered = fairtime.check_registration(protocol.A5_KAGGLE_CONFIG, self.config, self.experiment)
        self.assertEqual(registered['planned_trials'], {'smoke_a5_kaggle': 28, 'gate_a5_kaggle': 20, 'heldout_a5_kaggle': 1000})
        tests = self.experiment['ctest']
        self.assertEqual(len(set(tests)), 34)
        self.assertEqual(tests[:31], fairtime.REQUIRED_CTEST)
        for name, script in (('rp_bit_a5_core', 'cmake/RpBitA5Targets.cmake'), ('rp_bit_a5_worker', 'cmake/RpBitA5Targets.cmake'),
                             ('terrain_unit', 'CMakeLists.txt')):
            self.assertRegex((ROOT / script).read_text(encoding='utf-8'), rf'NAME {name}\b')
        gate, heldout = self.experiment['identity_gate'], self.experiment['heldout']
        self.assertEqual({k: v for k, v in gate.items() if k != 'phase'}, {k: v for k, v in fairtime.IDENTITY_GATE.items() if k != 'phase'})
        self.assertIn(gate['phase'], self.experiment['gates'])
        self.assertIn(self.config['phases'][gate['phase']]['planner_seeds'][0], gate['seeds'])
        execution = self.config['execution']
        self.assertEqual((execution['cores'], execution['validation_cores']), ([0], [0, 1, 2, 3]))
        self.assertIn(gate['core'], execution['cores'])
        self.assertEqual(self.config['phases'][heldout]['primary_method'], 'a5_rpbit_l33_w4000')
        self.assertEqual({phase['planning_budget_s'] for name, phase in self.config['phases'].items()
                          if name != 'smoke_a5_kaggle'}, {20.})
        self.assertEqual(self.experiment['module'], package_notebook.PROFILES['a5']['module'])
        # The registration freezes the planner, runner, validation and analysis sources, and they are unchanged.
        for name in ('src/RpBitA5.cpp', 'src/RpBit.cpp', 'src/SemRrtStar.cpp', 'src/Terrain.cpp', 'tools/rp_bit_validation.py',
                     'tools/analyze_rp_bit.py', 'tools/analyze_rp_bit_a5.py'):
            self.assertIn(name, registered['source_sha256'])

    def test_a_changed_config_or_source_is_refused(self):
        changed = copy.deepcopy(self.config)
        changed['methods']['a5_rpbit_l33_w4000']['batch_min'] = 400
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            path.write_text(json.dumps(changed), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'differs from the registration'):
                fairtime.check_registration(path, changed, self.experiment)
        check_spent(self, self.experiment)

    def test_gate_rules(self):
        entries = protocol.inventory(self.config, 'gate_a5_kaggle')
        good = [dict(trial_id=e['trial_id'], method=e['method'], success=True, correctness_errors=[],
                     iterations=9000 if e['method'] == protocol.NATIVE else None, solve_time_s=2.) for e in entries]

        def verdict(rows):
            with tempfile.TemporaryDirectory() as folder:
                directory = Path(folder) / 'gate_a5_kaggle'
                directory.mkdir()
                manifest = dict(entries=entries, sessions=[dict(collection_status='COMPLETE')], config_sha256='c', binary_sha256='b')
                (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                summary = dict(planned=len(entries), validated=len(rows), success=sum(r['success'] for r in rows),
                               correctness_failures=sum(bool(r['correctness_errors']) for r in rows), rows=rows)
                (directory / 'summary_full.json').write_text(json.dumps(summary), encoding='utf-8')
                return bootstrap.gate_verdict(directory, self.config, 'gate_a5_kaggle')
        self.assertTrue(verdict(good)['passed'])
        # A SEM-RRT* planner failure is a result; an A4 or A5 failure, or any correctness error, stops the run.
        for method, change, passed in ((protocol.NATIVE, dict(success=False), True),
                                       ('a5_rpbit_l33_w4000', dict(success=False), False),
                                       ('a5_rpbit_l33_w4000_eager', dict(success=False), False),
                                       ('a4_rpbit_l33_m20', dict(success=False), False),
                                       ('a5_rpbit_l33_w4000', dict(correctness_errors=['a5_seed_event_inconsistent']), False)):
            rows = copy.deepcopy(good)
            next(r for r in rows if r['method'] == method).update(change)
            self.assertEqual(verdict(rows)['passed'], passed, (method, change))



class A5TenSecondControllerTests(unittest.TestCase):
    """Same controller with the 10 s registration: only the A5 primary and the self-stop SEM-RRT*, fresh seeds."""

    def setUp(self):
        self.experiment = fairtime.EXPERIMENTS['a5_10s']
        self.config = protocol.load_config(self.experiment['config'])

    def test_registration_and_constants(self):
        registered = fairtime.check_registration(self.experiment['config'], self.config, self.experiment)
        self.assertEqual(registered['planned_trials'], {'smoke_a5_10s': 14, 'gate_a5_10s': 10, 'heldout_a5_10s': 500})
        # Same CTest set and sources as the 20 s A5 held-out, plus the verdict tool of this experiment.
        earlier = fairtime.EXPERIMENTS['a5']
        self.assertEqual(self.experiment['ctest'], earlier['ctest'])
        self.assertEqual(set(registered['source_sha256']) - set(read(earlier['registration'])['source_sha256']),
                         {'tools/analyze_rp_bit_a5_sem.py'})
        self.assertEqual(self.experiment['a5_verdict'], 'tools/analyze_rp_bit_a5_sem.py')
        gate, heldout = self.experiment['identity_gate'], self.experiment['heldout']
        self.assertEqual({k: v for k, v in gate.items() if k != 'phase'}, {k: v for k, v in fairtime.IDENTITY_GATE.items() if k != 'phase'})
        self.assertIn(gate['phase'], self.experiment['gates'])
        self.assertIn(self.config['phases'][gate['phase']]['planner_seeds'][0], gate['seeds'])
        self.assertIn(gate['core'], self.config['execution']['cores'])
        self.assertEqual(self.config['phases'][heldout]['primary_method'], 'a5_rpbit_l33_w4000')
        profile = package_notebook.PROFILES['a5_10s']
        self.assertEqual((profile['module'], profile['config'], profile['heldout']),
                         (self.experiment['module'], self.experiment['config'], heldout))

    def test_a_changed_config_or_source_is_refused(self):
        changed = copy.deepcopy(self.config)
        changed['phases'][self.experiment['heldout']]['planning_budget_s'] = 20.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            path.write_text(json.dumps(changed), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'differs from the registration'):
                fairtime.check_registration(path, changed, self.experiment)
        check_spent(self, self.experiment)

    def test_gate_rules(self):
        entries = protocol.inventory(self.config, 'gate_a5_10s')
        good = [dict(trial_id=e['trial_id'], method=e['method'], success=True, correctness_errors=[],
                     iterations=9000 if e['method'] == protocol.NATIVE else None, solve_time_s=2.) for e in entries]

        def verdict(rows):
            with tempfile.TemporaryDirectory() as folder:
                directory = Path(folder) / 'gate_a5_10s'
                directory.mkdir()
                manifest = dict(entries=entries, sessions=[dict(collection_status='COMPLETE')], config_sha256='c', binary_sha256='b')
                (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                summary = dict(planned=len(entries), validated=len(rows), success=sum(r['success'] for r in rows),
                               correctness_failures=sum(bool(r['correctness_errors']) for r in rows), rows=rows)
                (directory / 'summary_full.json').write_text(json.dumps(summary), encoding='utf-8')
                return bootstrap.gate_verdict(directory, self.config, 'gate_a5_10s')
        self.assertEqual(len(good), 10)
        self.assertTrue(verdict(good)['passed'])
        # A SEM-RRT* planner failure is a result; an A5 failure or any correctness error stops the run.
        for method, change, passed in ((protocol.NATIVE, dict(success=False), True),
                                       ('a5_rpbit_l33_w4000', dict(success=False), False),
                                       (protocol.NATIVE, dict(correctness_errors=['sem_convergence_inconsistent']), False)):
            rows = copy.deepcopy(good)
            next(r for r in rows if r['method'] == method).update(change)
            self.assertEqual(verdict(rows)['passed'], passed, (method, change))



class A5AblationControllerTests(unittest.TestCase):
    """Same controller with the ablation registration: 16 factorial cells and SEM-RRT*, A4 in the gate only."""

    def setUp(self):
        self.experiment = fairtime.EXPERIMENTS['a5_ablation']
        self.config = protocol.load_config(self.experiment['config'])

    def test_registration_and_constants(self):
        registered = fairtime.check_registration(self.experiment['config'], self.config, self.experiment)
        self.assertEqual(registered['planned_trials'], {'smoke_a5_abl': 119, 'gate_a5_abl': 90, 'heldout_a5_abl': 2550})
        earlier = fairtime.EXPERIMENTS['a5']
        self.assertEqual(self.experiment['ctest'], earlier['ctest'])
        self.assertEqual(set(registered['source_sha256']) - set(read(earlier['registration'])['source_sha256']),
                         {'tools/analyze_rp_bit_a5_ablation.py'})
        self.assertEqual((self.experiment['a5_verdict'], self.experiment['path_identity']),
                         ('tools/analyze_rp_bit_a5_ablation.py', True))
        gate, heldout = self.experiment['identity_gate'], self.experiment['heldout']
        self.assertEqual({k: v for k, v in gate.items() if k != 'phase'}, {k: v for k, v in fairtime.IDENTITY_GATE.items() if k != 'phase'})
        self.assertIn(gate['phase'], self.experiment['gates'])
        self.assertIn(self.config['phases'][gate['phase']]['planner_seeds'][0], gate['seeds'])
        self.assertIn(gate['core'], self.config['execution']['cores'])
        self.assertEqual(self.config['phases'][heldout]['primary_method'], 'a5_rpbit_l33_w4000')
        profile = package_notebook.PROFILES['a5_ablation']
        self.assertEqual((profile['module'], profile['config'], profile['heldout']),
                         (self.experiment['module'], self.experiment['config'], heldout))

    def test_a_changed_config_or_source_is_refused(self):
        changed = copy.deepcopy(self.config)
        changed['methods']['a5_abl_0110']['lazy_refine'] = False
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            path.write_text(json.dumps(changed), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'differs from the registration'):
                fairtime.check_registration(path, changed, self.experiment)
        check_spent(self, self.experiment)

    def test_gate_rules_with_final_path_identity(self):
        entries = protocol.inventory(self.config, 'gate_a5_abl')
        good = [dict(trial_id=e['trial_id'], method=e['method'], map_id=e['map_id'], planner_seed=e['planner_seed'],
                     success=True, correctness_errors=[], iterations=9000 if e['method'] == protocol.NATIVE else None,
                     solve_time_s=1., termination_reason='CONVERGED_NO_IMPROVEMENT', final_j_sem=100., final_cost_terrain_m=30.,
                     final_length_xy_m=29., final_pri=1., final_vertex_count=9, final_sharp_turn_count=0) for e in entries]

        def verdict(rows):
            with tempfile.TemporaryDirectory() as folder:
                directory = Path(folder) / 'gate_a5_abl'
                directory.mkdir()
                manifest = dict(protocol_id=protocol.PROTOCOL_ID, phase='gate_a5_abl', config=self.config, entries=entries,
                                sessions=[dict(collection_status='COMPLETE')], config_sha256='c', binary_sha256='b')
                (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                summary = dict(planned=len(entries), validated=len(rows), success=sum(r['success'] for r in rows),
                               correctness_failures=sum(bool(r['correctness_errors']) for r in rows), rows=rows)
                (directory / 'summary_full.json').write_text(json.dumps(summary), encoding='utf-8')
                return fairtime.path_identity(bootstrap.gate_verdict(directory, self.config, 'gate_a5_abl'), directory)
        self.assertEqual(len(good), 90)
        passed = verdict(good)
        self.assertTrue(passed['passed'], passed['problems'])
        self.assertEqual({k: v['checked'] for k, v in passed['path_identity'].items() if k != 'basis'},
                         {'c2_pairs': 40, 'cell_0000_vs_a4': 5})
        # A SEM-RRT* planner failure is a result; an A5 or A4 failure, or a different final path where the C2 shortcut
        # or cell 0000 must reproduce the same decisions, stops the run.
        for method, change, ok in ((protocol.NATIVE, dict(success=False), True),
                                   ('a5_abl_1011', dict(success=False), False),
                                   ('a4_rpbit_l33_m20', dict(final_length_xy_m=29.5), False),
                                   ('a5_abl_0100', dict(final_j_sem=100.5), False),
                                   (protocol.NATIVE, dict(final_j_sem=150.), True)):
            rows = copy.deepcopy(good)
            next(r for r in rows if r['method'] == method).update(change)
            self.assertEqual(verdict(rows)['passed'], ok, (method, change))


class A5PutnControllerTests(unittest.TestCase):
    """Same controller with the A5 vs SEM-RRT* and PUTN registration: four methods, 20 s cap, fresh seeds."""
    PUTN_SOURCES = {'src/PutnStatic.cpp', 'include/terrain25d/PutnStatic.hpp', 'src/TerrainC.cpp',
                    'include/terrain25d/TerrainC.h', 'tools/terrain_compare_bridge.py', 'tools/native_point_cloud.py',
                    'cmake/TerrainCompareTargets.cmake'}

    def setUp(self):
        self.experiment = fairtime.EXPERIMENTS['a5_putn']
        self.config = protocol.load_config(self.experiment['config'])

    def test_registration_and_constants(self):
        registered = fairtime.check_registration(self.experiment['config'], self.config, self.experiment)
        self.assertEqual(registered['planned_trials'], {'smoke_a5_putn': 28, 'gate_a5_putn': 20, 'heldout_a5_putn': 1000})
        # The CTest groups of the A5 held-out plus the PUTN groups of the PUTN held-out.
        a5, putn = fairtime.EXPERIMENTS['a5'], fairtime.EXPERIMENTS['putn']
        tests = self.experiment['ctest']
        self.assertEqual((len(tests), set(tests)), (37, set(a5['ctest']) | set(putn['ctest'])))
        self.assertEqual(tests[:34], a5['ctest'])
        # Sources: those of the A5 held-out, unchanged, plus the PUTN port and this experiment's verdict tool.
        self.assertEqual(set(registered['source_sha256']) - set(read(a5['registration'])['source_sha256']),
                         self.PUTN_SOURCES | {'tools/analyze_rp_bit_a5_putn.py'})
        self.assertEqual(self.experiment['a5_verdict'], 'tools/analyze_rp_bit_a5_putn.py')
        gate, heldout = self.experiment['identity_gate'], self.experiment['heldout']
        self.assertEqual({k: v for k, v in gate.items() if k != 'phase'}, {k: v for k, v in fairtime.IDENTITY_GATE.items() if k != 'phase'})
        self.assertIn(gate['phase'], self.experiment['gates'])
        self.assertIn(self.config['phases'][gate['phase']]['planner_seeds'][0], gate['seeds'])
        self.assertIn(gate['core'], self.config['execution']['cores'])
        self.assertEqual(self.config['phases'][heldout]['primary_method'], 'a5_rpbit_l33_w4000')
        profile = package_notebook.PROFILES['a5_putn']
        self.assertEqual((profile['module'], profile['config'], profile['heldout']),
                         (self.experiment['module'], self.experiment['config'], heldout))

    def test_a_changed_config_or_source_is_refused(self):
        changed = copy.deepcopy(self.config)
        changed['methods']['putn_slope35']['tau_slope_cap_deg'] = 30.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            path.write_text(json.dumps(changed), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'differs from the registration'):
                fairtime.check_registration(path, changed, self.experiment)
        check_spent(self, self.experiment)

    def test_gate_rules(self):
        entries = protocol.inventory(self.config, 'gate_a5_putn')
        good = [dict(trial_id=e['trial_id'], method=e['method'], success=True, correctness_errors=[],
                     iterations=9000 if e['method'] != 'a5_rpbit_l33_w4000' else None, solve_time_s=2.) for e in entries]

        def verdict(rows):
            with tempfile.TemporaryDirectory() as folder:
                directory = Path(folder) / 'gate_a5_putn'
                directory.mkdir()
                manifest = dict(entries=entries, sessions=[dict(collection_status='COMPLETE')], config_sha256='c', binary_sha256='b')
                (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                summary = dict(planned=len(entries), validated=len(rows), success=sum(r['success'] for r in rows),
                               correctness_failures=sum(bool(r['correctness_errors']) for r in rows), rows=rows)
                (directory / 'summary_full.json').write_text(json.dumps(summary), encoding='utf-8')
                return bootstrap.gate_verdict(directory, self.config, 'gate_a5_putn')
        self.assertEqual(len(good), 20)
        self.assertTrue(verdict(good)['passed'])
        # A SEM-RRT* or PUTN planner failure is a result; an A5 failure or any correctness error stops the run.
        for method, change, passed in ((protocol.NATIVE, dict(success=False), True),
                                       ('putn_source', dict(success=False), True),
                                       ('putn_slope35', dict(success=False), True),
                                       ('a5_rpbit_l33_w4000', dict(success=False), False),
                                       ('putn_slope35', dict(correctness_errors=['putn_convergence_inconsistent']), False),
                                       (protocol.NATIVE, dict(correctness_errors=['sem_convergence_inconsistent']), False)):
            rows = copy.deepcopy(good)
            next(r for r in rows if r['method'] == method).update(change)
            self.assertEqual(verdict(rows)['passed'], passed, (method, change))


class LatticeControllerTests(unittest.TestCase):
    """Same controller with the lattice baseline registration: SEM-RRT*, RP-BIT* and the c4 and safe lattice arms, 20 s cap."""
    ARMS = ('a5_rpbit_l33_w4000', 'lattice_c4_l33', 'lattice_safe_l33')
    LATTICE_SOURCES = {'src/RpLattice.cpp', 'include/terrain25d/RpLattice.hpp', 'apps/RpLatticeWorker.inc',
                       'cmake/RpLatticeTargets.cmake', 'tools/sem_exposure_validation.py', 'tools/analyze_rp_bit_lattice.py'}

    def setUp(self):
        self.experiment = fairtime.EXPERIMENTS['lattice']
        self.config = protocol.load_config(self.experiment['config'])

    def test_registration_and_constants(self):
        registered = fairtime.check_registration(self.experiment['config'], self.config, self.experiment)
        self.assertEqual(registered['planned_trials'], {'smoke_lattice': 28, 'gate_lattice': 20, 'heldout_lattice': 1000})
        a5 = fairtime.EXPERIMENTS['a5']
        tests = self.experiment['ctest']
        self.assertEqual((len(set(tests)), tests[:34]), (36, a5['ctest']))
        for name in ('rp_lattice_core', 'rp_lattice_worker'):
            self.assertRegex((ROOT / 'cmake/RpLatticeTargets.cmake').read_text(encoding='utf-8'), rf'NAME {name}\b')
        # Sources: the files the A5 held-out froze (some edited since, for this baseline) plus the lattice files.
        self.assertEqual(set(registered['source_sha256']) - set(read(a5['registration'])['source_sha256']), self.LATTICE_SOURCES)
        self.assertEqual((self.experiment['a5_verdict'], self.experiment['strict']), ('tools/analyze_rp_bit_lattice.py', self.ARMS))
        self.assertTrue(self.experiment['seed_identity'])
        gate, heldout = self.experiment['identity_gate'], self.experiment['heldout']
        self.assertEqual({k: v for k, v in gate.items() if k != 'phase'}, {k: v for k, v in fairtime.IDENTITY_GATE.items() if k != 'phase'})
        self.assertIn(gate['phase'], self.experiment['gates'])
        self.assertIn(self.config['phases'][gate['phase']]['planner_seeds'][0], gate['seeds'])
        self.assertIn(gate['core'], self.config['execution']['cores'])
        self.assertEqual(self.config['phases'][heldout]['primary_method'], self.ARMS[0])
        self.assertEqual(set(self.config['phases'][heldout]['methods']), {protocol.NATIVE, *self.ARMS})
        profile = package_notebook.PROFILES['lattice']
        self.assertEqual((profile['module'], profile['config'], profile['heldout']),
                         (self.experiment['module'], self.experiment['config'], heldout))

    def test_a_changed_config_or_source_is_refused(self):
        changed = copy.deepcopy(self.config)
        changed['methods']['lattice_safe_l33']['variant'] = 'c4'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            path.write_text(json.dumps(changed), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'differs from the registration'):
                fairtime.check_registration(path, changed, self.experiment)
        check_spent(self, self.experiment)

    def test_gate_rules(self):
        entries = protocol.inventory(self.config, 'gate_lattice')
        good = [dict(trial_id=e['trial_id'], method=e['method'], success=True, correctness_errors=[],
                     iterations=9000 if e['method'] == protocol.NATIVE else None, solve_time_s=2.) for e in entries]

        def verdict(rows):
            with tempfile.TemporaryDirectory() as folder:
                directory = Path(folder) / 'gate_lattice'
                directory.mkdir()
                manifest = dict(entries=entries, sessions=[dict(collection_status='COMPLETE')], config_sha256='c', binary_sha256='b')
                (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                summary = dict(planned=len(entries), validated=len(rows), success=sum(r['success'] for r in rows),
                               correctness_failures=sum(bool(r['correctness_errors']) for r in rows), rows=rows)
                (directory / 'summary_full.json').write_text(json.dumps(summary), encoding='utf-8')
                return bootstrap.gate_verdict(directory, self.config, 'gate_lattice')
        self.assertEqual(len(good), 20)
        self.assertTrue(verdict(good)['passed'])
        # A failure of SEM-RRT* or of a lattice arm is a result; an RP-BIT* failure or any correctness error stops the run.
        for method, change, passed in ((protocol.NATIVE, dict(success=False), True),
                                       ('lattice_c4_l33', dict(success=False), True),
                                       ('lattice_safe_l33', dict(success=False), True),
                                       ('a5_rpbit_l33_w4000', dict(success=False), False),
                                       ('lattice_safe_l33', dict(correctness_errors=['rp_lattice_publication_inconsistent']), False)):
            rows = copy.deepcopy(good)
            next(r for r in rows if r['method'] == method).update(change)
            self.assertEqual(verdict(rows)['passed'], passed, (method, change))

    def test_c4_must_end_on_the_rp_bit_seed(self):
        entries = protocol.inventory(self.config, 'gate_lattice')

        def gate(c4_status='published', c4_path=b'x,y\n1,2\n', seed_status='published', seed_path=b'x,y\n1,2\n'):
            with tempfile.TemporaryDirectory() as folder:
                directory = Path(folder) / 'gate_lattice'
                for entry in entries:
                    trial = directory / 'trials' / entry['trial_id']
                    (trial / 'snapshots/snapshot_0').mkdir(parents=True)
                    worker = dict(lattice_status=c4_status) if entry['method'] == 'lattice_c4_l33' else dict(seed_status=seed_status)
                    (trial / 'worker.json').write_text(json.dumps(worker), encoding='utf-8')
                    origin = 'a5_lattice_seed_refined' if seed_status == 'published' else 'rp_refinement'
                    (trial / 'progress.jsonl').write_text(json.dumps(dict(event_origin=origin, snapshot_id='snapshot_0')) + '\n',
                                                         encoding='utf-8')
                    path = c4_path if entry['method'] == 'lattice_c4_l33' else seed_path
                    (trial / 'snapshots/snapshot_0/path_xy.csv').write_bytes(path)
                manifest = dict(protocol_id=protocol.PROTOCOL_ID, phase='gate_lattice', config=self.config, entries=entries,
                                config_sha256='c', binary_sha256='b')
                (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                return fairtime.seed_identity(dict(passed=True, problems=[]), directory)
        self.assertTrue(gate()['passed'])
        self.assertTrue(gate(c4_status='lattice_unsafe', seed_status='seed_unsafe')['passed'])
        for change in (dict(c4_path=b'x,y\n1,3\n'), dict(c4_status='lattice_unsafe'), dict(seed_status='seed_unsafe')):
            out = gate(**change)
            self.assertFalse(out['passed'], change)
            self.assertEqual(out['c4_equals_rp_bit_seed']['checked'], 5)


class OmplControllerTests(unittest.TestCase):
    """Same controller with the OMPL baseline registration: twelve methods, 20 s cap, fresh seeds."""
    PRIMARY = 'a5_rpbit_l33_w4000'
    STRICT = (PRIMARY, 'sem_refine_l33', 'lattice_safe_l33')
    OMPL_SOURCES = {'src/RpOmpl.cpp', 'include/terrain25d/RpOmpl.hpp', 'apps/RpOmplWorker.inc', 'cmake/RpOmplTargets.cmake',
                    'tools/analyze_rp_bit_ompl.py', 'apps/RpRefineReplayWorker.inc', 'cmake/RpRefineReplayTargets.cmake',
                    'src/OmplIntegration.cpp', 'include/terrain25d/OmplIntegration.hpp',
                    'patches/ompl-1.7.0-aitstar-paper-formulas.patch',
                    'patches/ompl-1.7.0-rrtstar-admissible-terrain-heuristic.patch',
                    'tools/apply_aitstar_patch.py', 'tools/apply_rrtstar_patch.py', 'tools/build_dependencies.py'}

    def setUp(self):
        self.experiment = fairtime.EXPERIMENTS['ompl']
        self.config = protocol.load_config(self.experiment['config'])

    def test_registration_and_constants(self):
        registered = fairtime.check_registration(self.experiment['config'], self.config, self.experiment)
        self.assertEqual(registered['planned_trials'], {'smoke_ompl': 84, 'gate_ompl': 60, 'heldout_ompl': 1800})
        lattice = fairtime.EXPERIMENTS['lattice']
        tests = self.experiment['ctest']
        self.assertEqual((len(set(tests)), len(tests), tests[:36]), (41, 41, lattice['ctest']))
        for name, file in (('rp_ompl_core', 'RpOmplTargets'), ('rp_ompl_worker', 'RpOmplTargets'),
                           ('rp_refine_replay_worker', 'RpRefineReplayTargets'), ('ompl_policies', 'OmplTargets'),
                           ('aitstar_paper_formulas', 'OmplTargets')):
            self.assertIn(name, tests)
            self.assertRegex((ROOT / f'cmake/{file}.cmake').read_text(encoding='utf-8'), rf'NAME {name}\b')
        # Sources: the files the lattice run froze (some edited since, for these baselines), the baselines, the replay
        # and the OMPL adapter and patches they rely on.
        self.assertEqual(set(registered['source_sha256']) - set(read(lattice['registration'])['source_sha256']), self.OMPL_SOURCES)
        self.assertFalse(set(read(lattice['registration'])['source_sha256']) - set(registered['source_sha256']))
        self.assertEqual((self.experiment['a5_verdict'], self.experiment['strict'], self.experiment['all_completed']),
                         ('tools/analyze_rp_bit_ompl.py', self.STRICT, True))
        self.assertFalse(self.experiment.get('seed_identity'))
        gate, heldout = self.experiment['identity_gate'], self.experiment['heldout']
        self.assertEqual({k: v for k, v in gate.items() if k != 'phase'}, {k: v for k, v in fairtime.IDENTITY_GATE.items() if k != 'phase'})
        self.assertIn(gate['phase'], self.experiment['gates'])
        self.assertIn(self.config['phases'][gate['phase']]['planner_seeds'][0], gate['seeds'])
        self.assertIn(gate['core'], self.config['execution']['cores'])
        phase = self.config['phases'][heldout]
        self.assertEqual((phase['primary_method'], len(phase['methods'])), (self.PRIMARY, 12))
        self.assertTrue(set(self.STRICT) <= set(phase['methods']))
        profile = package_notebook.PROFILES['ompl']
        self.assertEqual((profile['module'], profile['config'], profile['heldout']),
                         (self.experiment['module'], self.experiment['config'], heldout))

    def test_a_changed_config_or_source_is_refused(self):
        changed = copy.deepcopy(self.config)
        changed['methods']['ompl_ait_l33']['window_samples'] = 8000
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            path.write_text(json.dumps(changed), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'differs from the registration'):
                fairtime.check_registration(path, changed, self.experiment)
        check_spent(self, self.experiment)

    def verdict(self, rows, entries, **kwargs):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / 'gate_ompl'
            directory.mkdir()
            manifest = dict(entries=entries, sessions=[dict(collection_status='COMPLETE')], config_sha256='c', binary_sha256='b')
            (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            summary = dict(planned=len(entries), validated=len(rows), success=sum(r['success'] for r in rows),
                           correctness_failures=sum(bool(r['correctness_errors']) for r in rows), rows=rows)
            (directory / 'summary_full.json').write_text(json.dumps(summary), encoding='utf-8')
            return bootstrap.gate_verdict(directory, self.config, 'gate_ompl', **kwargs)

    def test_gate_rules(self):
        entries = protocol.inventory(self.config, 'gate_ompl')
        good = [dict(trial_id=e['trial_id'], method=e['method'], success=True, correctness_errors=[], execution_status='COMPLETED',
                     iterations=9000 if e['method'] == protocol.NATIVE else None, solve_time_s=2.) for e in entries]
        self.assertEqual(len(good), 60)
        passed = self.verdict(good, entries, all_completed=True)
        self.assertTrue(passed['passed'], passed['problems'])
        # Times are reported per arm: the eight OMPL arms share one kind.
        self.assertEqual({name: len(times) for name, times in passed['solve_time_by_method_s'].items()},
                         {name: 5 for name in self.config['methods']})
        baselines = [name for name in self.config['methods'] if name != self.PRIMARY]
        self.assertEqual(len(baselines), 11)
        for method in baselines:
            change = lambda update: [dict(r, **update) if r is next(x for x in good if x['method'] == method) else r for r in good]
            # A completed run without a solution is a result; a process that did not complete fails the gate.
            self.assertTrue(self.verdict(change(dict(success=False)), entries, all_completed=True)['passed'], method)
            for update in (dict(execution_status='CRASH'), dict(execution_status='WATCHDOG'),
                           dict(execution_status='FAILED', unavailable_reason='no_worker_output'),
                           dict(unavailable_reason='no_worker_output'), dict(correctness_errors=['x'])):
                rows = change(dict(dict(success=False), **update))
                self.assertFalse(self.verdict(rows, entries, all_completed=True)['passed'], (method, update))
        crashed = [dict(r, success=False, execution_status='CRASH') if r['method'] == 'ompl_ait_l33' else r for r in good]
        self.assertTrue(self.verdict(crashed, entries)['passed'])       # the earlier experiments keep their registered rule
        rows = [dict(r, success=False) if r['method'] == self.PRIMARY else r for r in good]
        self.assertFalse(self.verdict(rows, entries, all_completed=True)['passed'])


class A5PotentialControllerTests(unittest.TestCase):
    """Same controller with the potential-off registration: seven methods, 20 s cap, fresh seeds."""
    PRIMARY = 'a5_rpbit_l33_w4000'
    STRICT = (PRIMARY, 'a5_rpbit_l33_w4000_noseed', 'a5_rpbit_l33_w4000_nopot')

    def setUp(self):
        self.experiment = fairtime.EXPERIMENTS['a5_potential']
        self.config = protocol.load_config(self.experiment['config'])

    def test_registration_and_constants(self):
        registered = fairtime.check_registration(self.experiment['config'], self.config, self.experiment)
        self.assertEqual(registered['planned_trials'], {'smoke_a5_pot': 49, 'gate_a5_pot': 35, 'heldout_a5_pot': 1050})
        self.assertEqual(self.experiment['ctest'], fairtime.EXPERIMENTS['a5']['ctest'])
        # Sources: the files the OMPL run froze (three edited since, for this experiment) plus the verdict tool.
        ompl = read(fairtime.EXPERIMENTS['ompl']['registration'])['source_sha256']
        self.assertEqual(set(registered['source_sha256']) - set(ompl), {'tools/analyze_rp_bit_a5_potential.py'})
        self.assertFalse(set(ompl) - set(registered['source_sha256']))
        self.assertEqual((self.experiment['a5_verdict'], self.experiment['strict'], self.experiment['all_completed']),
                         ('tools/analyze_rp_bit_a5_potential.py', self.STRICT, True))
        self.assertFalse(self.experiment.get('spent') or self.experiment.get('seed_identity') or self.experiment.get('path_identity'))
        gate, heldout = self.experiment['identity_gate'], self.experiment['heldout']
        self.assertEqual({k: v for k, v in gate.items() if k != 'phase'}, {k: v for k, v in fairtime.IDENTITY_GATE.items() if k != 'phase'})
        self.assertIn(gate['phase'], self.experiment['gates'])
        self.assertIn(self.config['phases'][gate['phase']]['planner_seeds'][0], gate['seeds'])
        self.assertIn(gate['core'], self.config['execution']['cores'])
        phase = self.config['phases'][heldout]
        self.assertEqual((phase['primary_method'], len(phase['methods'])), (self.PRIMARY, 7))
        self.assertTrue(set(self.STRICT) <= set(phase['methods']))
        profile = package_notebook.PROFILES['a5_potential']
        self.assertEqual((profile['module'], profile['config'], profile['heldout']),
                         (self.experiment['module'], self.experiment['config'], heldout))

    def test_a_changed_config_or_source_is_refused(self):
        changed = copy.deepcopy(self.config)
        changed['methods']['a5_rpbit_l33_w4000_nopot']['window_samples'] = 8000
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            path.write_text(json.dumps(changed), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'differs from the registration'):
                fairtime.check_registration(path, changed, self.experiment)
        real = fairtime.file_hash
        for path in ('apps/RpBitA5Worker.inc', 'tools/rp_bit_validation.py', 'tools/analyze_rp_bit_a5_potential.py'):
            with mock.patch.object(fairtime, 'file_hash', lambda p, name=Path(path).name: '0' * 64 if Path(p).name == name else real(p)):
                with self.assertRaisesRegex(ValueError, 'source differs from the registration: ' + path):
                    fairtime.check_registration(self.experiment['config'], self.config, self.experiment)

    def test_gate_rules(self):
        entries = protocol.inventory(self.config, 'gate_a5_pot')
        good = [dict(trial_id=e['trial_id'], method=e['method'], success=True, correctness_errors=[], execution_status='COMPLETED',
                     iterations=9000 if e['method'] == protocol.NATIVE else None, solve_time_s=2.) for e in entries]
        self.assertEqual(len(good), 35)

        def verdict(rows):
            with tempfile.TemporaryDirectory() as folder:
                directory = Path(folder) / 'gate_a5_pot'
                directory.mkdir()
                manifest = dict(entries=entries, sessions=[dict(collection_status='COMPLETE')], config_sha256='c', binary_sha256='b')
                (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                summary = dict(planned=len(entries), validated=len(rows), success=sum(r['success'] for r in rows),
                               correctness_failures=sum(bool(r['correctness_errors']) for r in rows), rows=rows)
                (directory / 'summary_full.json').write_text(json.dumps(summary), encoding='utf-8')
                return bootstrap.gate_verdict(directory, self.config, 'gate_a5_pot', all_completed=True)
        self.assertTrue(verdict(good)['passed'])
        # A SEM-RRT* failure is a result; a failure of any RP-BIT* or base arm, a crash or a correctness error stops the run.
        for method, change, passed in ((protocol.NATIVE, dict(success=False), True),
                                       (protocol.NATIVE, dict(success=False, execution_status='CRASH'), False),
                                       ('a5_rpbit_l33_w4000_nopot', dict(success=False), False),
                                       ('a4_rpbit_l33_m20_nopotential', dict(success=False), False),
                                       ('a4_rpbit_l33_m20_norefine', dict(success=False), False),
                                       ('a5_rpbit_l33_w4000_noseed', dict(correctness_errors=['potential_switch_inconsistent']), False)):
            rows = copy.deepcopy(good)
            next(r for r in rows if r['method'] == method).update(change)
            self.assertEqual(verdict(rows)['passed'], passed, (method, change))


if __name__ == '__main__':
    unittest.main()
