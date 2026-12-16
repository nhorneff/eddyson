"""Performance calculations need no solver bindings or plotting dependencies."""
import contextlib
import io
import unittest

from reference_repos.eddyson.src.eddyson.performance.metrics import metrics_store, compute_metrics


class PerformanceMetricsTests(unittest.TestCase):
    def test_gpu_normalization_and_numeric_strings(self):
        result = compute_metrics({
            'domain': {'number_of_cells': '2e6', 'memory_usage_in_GB': 4},
            'hardware': {'hardware_type': 'gpu', 'ngpus': 2},
            'performance': {'tts_in_s': 100, 'simulated_time_in_s': 20, 'average_gpu_power_in_w': 180, 'number_of_iterations': 500},
            'turbine': {'revolution_time_in_s': 2, 'number_of_iterations_per_revolution': 50},
        }, gpu_power=999)
        self.assertEqual(result['memory_per_cell_kb'], 2)
        self.assertEqual(result['t2s_s'], 100)
        self.assertEqual(result['updates_per_s'], 1e7)
        self.assertEqual(result['avg_power_w'], 360)
        self.assertEqual(result['e2s_wh'], 10)
        self.assertEqual(result['energy_wh'], 10)

    def test_cpu_estimate_requires_explicit_power_count(self):
        dataset = {
            'hardware_properties': {'hardware_type': 'cpu', 'peak_power_per_cpu_in_W': 170, 'idle_power_per_cpu_in_W': 70},
            'hardware_usage': {'nnodes': 17, 'nprocs_per_node': 32},
        }
        self.assertIsNone(compute_metrics(dataset, loading=0.5)['avg_power_w'])
        dataset['hardware_usage']['power_rated_cpu_count'] = 34
        self.assertEqual(compute_metrics(dataset, loading=0.5)['avg_power_w'], 4080)

    def test_partial_solver_and_stdout(self):
        store = metrics_store()
        store.add_dataset('structural', {'performance': {'tts_in_s': 10, 'simulated_time_in_s': 20}})
        store.add_dataset('empty', {})
        store.compute_all()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            store.print_metrics(reference_label='structural')
        self.assertIn('Wall time per simulated second [s/s]: 0.5', output.getvalue())
        self.assertIn('E2S [Wh]: -', output.getvalue())
        self.assertIn('structural', store.get_latex_performance_table())

    def test_invalid_measurements_include_solver_name(self):
        for runtime_key in ('t2s_in_s', 'tts_in_s'):
            for value in (0, -1, float('nan'), float('inf')):
                with self.subTest(runtime_key=runtime_key, value=value):
                    store = metrics_store()
                    store.add_dataset('invalid', {'performance': {runtime_key: value}})
                    with self.assertRaisesRegex(ValueError, 'invalid:'):
                        store.compute_all()

    def test_cpu_count_formats(self):
        from reference_repos.eddyson.src.eddyson.performance.metrics import cpu_core_count
        self.assertEqual(cpu_core_count({'n_cpu_cores': 360}), 360)
        self.assertEqual(cpu_core_count({'nnodes': 17, 'nprocs_per_node': 32}), 544)
        with self.assertRaises(ValueError):
            cpu_core_count({'nnodes': 17, 'nprocs_per_node': 32, 'n_cpu_cores': 360})
        with self.assertRaises(ValueError):
            cpu_core_count({'nnodes': 17})
        with self.assertRaises(ValueError):
            cpu_core_count({'n_cpu_cores': 1.5})

    def test_scaling_preserves_rates_and_measurements(self):
        from reference_repos.eddyson.src.eddyson.performance.metrics import scale_to_simulation_time
        dataset = {
            'performance': {'simulated_time_in_s': 310, 'tts_in_s': 2370, 'average_total_power_in_w': 100, 'number_of_iterations': 620},
            'domain': {'number_of_cells': 100, 'memory_usage_in_GB': 2},
            'turbine': {'revolution_time_in_s': 10, 'number_of_iterations_per_revolution': 20},
        }
        scaled = scale_to_simulation_time(dataset, 300)
        original_metrics, scaled_metrics = compute_metrics(dataset), compute_metrics(scaled)
        self.assertAlmostEqual(scaled_metrics['tts_s'], 2370 * 300 / 310)
        self.assertAlmostEqual(scaled_metrics['energy_wh'], original_metrics['energy_wh'] * 300 / 310)
        for key in ('updates_per_s', 'avg_power_w', 'memory_gb'):
            self.assertAlmostEqual(original_metrics[key], scaled_metrics[key])
        self.assertAlmostEqual(scaled_metrics['t2s_s'], original_metrics['t2s_s'] * 300 / 310)
        self.assertAlmostEqual(scaled_metrics['e2s_wh'], original_metrics['e2s_wh'] * 300 / 310)
        self.assertEqual(dataset['performance']['simulated_time_in_s'], 310)
        for invalid in (None, 0, -1):
            with self.assertRaises(ValueError):
                scale_to_simulation_time(dataset, invalid)
        store = metrics_store()
        store.add_dataset('BR', dataset)
        store.compute_all(target_simulated_time_s=300)
        self.assertEqual(store.raw['BR']['performance']['simulated_time_in_s'], 310)
        self.assertEqual(store.computed['BR']['sim_time_s'], 300)
        store.compute_all()
        self.assertEqual(store.computed['BR']['sim_time_s'], 310)

    def test_store_owns_its_data(self):
        dataset = {'performance': {'tts_in_s': 10}}
        store = metrics_store()
        store.add_dataset('solver', dataset)
        dataset['performance']['tts_in_s'] = 20
        store.raw['solver']['performance']['tts_in_s'] = 30
        store.compute_all()
        store.computed['solver']['tts_s'] = 40
        self.assertEqual(store.computed['solver']['tts_s'], 10)
        store.add_dataset('solver', dataset)
        self.assertNotIn('solver', store.computed)

    def test_per_core_power(self):
        result = compute_metrics({
            'hardware_properties': {'hardware_type': 'cpu', 'peak_power_per_core_in_W': 5, 'idle_power_per_core_in_W': 1},
            'hardware_usage': {'nnodes': 2, 'nprocs_per_node': 32},
        }, loading=0.5)
        self.assertEqual(result['avg_power_w'], 192)

    def test_cpu_utilization_percentage(self):
        dataset = {
            'hardware_properties': {'hardware_type': 'cpu', 'peak_power_per_core_in_W': 5, 'idle_power_per_core_in_W': 1},
            'hardware_usage': {'n_cpu_cores': 10, 'processor_usage_in_percent': 100},
            'performance': {'tts_in_s': 3600},
        }
        self.assertEqual(compute_metrics(dataset)['e2s_wh'], 50)
        dataset['hardware_usage']['processor_usage_in_percent'] = 0
        self.assertEqual(compute_metrics(dataset)['e2s_wh'], 10)
        dataset['hardware_usage']['processor_usage_in_percent'] = 50
        self.assertEqual(compute_metrics(dataset)['e2s_wh'], 30)
        for invalid in (-1, 101):
            dataset['hardware_usage']['processor_usage_in_percent'] = invalid
            with self.assertRaises(ValueError):
                compute_metrics(dataset)

    def test_nested_cpu_hardware_and_allocated_core_load(self):
        dataset = {
            'hardware': {'hardware_type': 'cpu only', 'n_cpus_per_node': 2,
                         'cpu': {'peak_power_per_cpu_in_W': 170, 'idle_power_per_cpu_in_W': 75,
                                 'n_cores_per_cpu': 16, 'n_threads_per_cpu': 32}},
            'hardware_usage': {'n_nodes': 12, 'n_cores_per_node': 30},
            'performance': {'t2s_in_s': 4380},
        }
        result = compute_metrics(dataset)
        self.assertEqual(result['n_cpu_cores'], 360)
        self.assertEqual(result['processor_usage_in_percent'], 93.75)
        self.assertEqual(result['avg_power_w'], 3937.5)
        self.assertAlmostEqual(result['e2s_wh'], 4790.625)
        dataset['hardware_usage'] = {'n_nodes': 1, 'n_cores_per_node': 8}
        self.assertEqual(compute_metrics(dataset)['avg_power_w'], 197.5)
        dataset['hardware_usage']['processor_usage_in_percent'] = 50
        self.assertEqual(compute_metrics(dataset)['avg_power_w'], 173.75)
        dataset['hardware_usage']['n_cores_per_node'] = 33
        with self.assertRaises(ValueError):
            compute_metrics(dataset)


class MeasuredEnergyTests(unittest.TestCase):
    def test_t2s_schema_scales_measured_energy_and_prefers_new_runtime(self):
        dataset = {
            'hardware': {'hardware_type': 'gpu', 'ngpus': 1},
            'performance': {'simulated_time_in_s': 310, 't2s_in_s': '100', 'tts_in_s': 999,
                            'e2s_in_kwh': 0.002, 'average_gpu_power_in_w': 999},
        }
        store = metrics_store()
        store.add_dataset('VF-AL', dataset)
        store.compute_all(target_simulated_time_s=300)
        result = store.computed['VF-AL']
        self.assertAlmostEqual(result['t2s_s'], 100 * 300 / 310)
        self.assertAlmostEqual(result['e2s_wh'] / 1000, 0.002 * 300 / 310)
        self.assertAlmostEqual(result['avg_power_w'], 72)
        self.assertEqual(store.raw['VF-AL'], dataset)
        store.compute_all()
        self.assertEqual(store.computed['VF-AL']['t2s_s'], 100)
        self.assertEqual(store.computed['VF-AL']['e2s_wh'], 2)

    def test_measured_energy_scaling_and_reporting(self):
        dataset = {'performance': {'simulated_time_in_s': 310,
                   'tts_in_s': 64.88140585646033, 'e2s_in_kwh': 0.0011016532208333334,
                   'average_total_power_in_w': 999}}
        store = metrics_store()
        store.add_dataset('HAWC2', dataset)
        store.compute_all(target_simulated_time_s=300)
        result = store.computed['HAWC2']
        self.assertAlmostEqual(result['t2s_s'], 64.88140585646033 * 300 / 310)
        self.assertAlmostEqual(result['e2s_wh'], 1.1016532208333334 * 300 / 310)
        self.assertEqual(result['energy_wh'], result['e2s_wh'])
        self.assertAlmostEqual(result['avg_power_w'], 1.1016532208333334 * 3600 / 64.88140585646033)
        self.assertEqual(store.raw['HAWC2'], dataset)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            store.print_metrics()
        self.assertIn('E2S [Wh]: 1.06612', output.getvalue())
        self.assertIn('HAWC2', store.get_latex_performance_table())

    def test_measured_energy_without_runtime_and_zero(self):
        self.assertEqual(compute_metrics({'performance': {'e2s_in_kwh': 0.002}})['e2s_wh'], 2)
        result = compute_metrics({'performance': {'e2s_in_kwh': 0, 'tts_in_s': 10}})
        self.assertEqual(result['e2s_wh'], 0)
        self.assertEqual(result['avg_power_w'], 0)
        for invalid in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                compute_metrics({'performance': {'e2s_in_kwh': invalid}})
