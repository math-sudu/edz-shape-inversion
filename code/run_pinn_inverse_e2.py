import copy
import json
from pathlib import Path
import time
import numpy as np
import torch
from edzshape.pinn import MixedField, tensor
from edzshape.pinn_local_response import LocalResponse, forcing_arrays
from edzshape.pinn_m3_observations import validate_data_only
from edzshape.pinn_profiled_inverse import amplitude_profile, bounded_least_squares, optimize_parameters, physical_loss
from edzshape.pinn_response_field import response_readings, tangent_loss
from edzshape.pinn_sensitivity import GeometryAtQ, fixed_readings
from edzshape.pinn_shape_information import boundary_metric, spectrum
from run_pinn_response_f2 import read, utc, write
ROOT = Path(__file__).resolve().parents[1]
NAMES = ['Re_dc1', 'Im_dc2', 'Re_dc3', 'Im_dc1', 'Re_dc2', 'Im_dc3', 'log_radius']

def atomic_json(path, data):
    temporary = path.with_suffix('.tmp')
    write(temporary, data)
    temporary.replace(path)

def save(path, data):
    temporary = path.with_suffix('.tmp')
    torch.save(data, temporary)
    temporary.replace(path)

def state_dict(module):
    return {key: value.detach().clone() for key, value in module.state_dict().items()}

def field_from(state, cfg):
    field = MixedField(**cfg['base_network'])
    field.load_state_dict(state, strict=True)
    return field

def reading(field, geometry, q, arrays, cfg):
    with torch.no_grad():
        return fixed_readings(field, geometry, tensor(q), arrays['points'], tensor(arrays['weights']), cfg['reader_amplitude']).numpy()

class InversePath:

    def __init__(self, name, settings, start_state, out, arrays, geometry, cfg, readers):
        self.name, self.settings, self.out = (name, settings, out)
        self.directory = out / name
        self.directory.mkdir()
        self.arrays, self.geometry, self.cfg = (arrays, geometry, cfg)
        self.data = validate_data_only(read(ROOT / settings['inputs'][name]))
        self.indices = [readers['indices'].index(i) for i in self.data['indices']]
        self.started = time.perf_counter()
        self.anchor = copy.deepcopy(start_state)
        self.entries = {}
        self.accepted = []
        self.trials = 0
        self.current_phase = 'initial'
        self._register_initial()

    def stop_requested(self):
        if (self.out / 'STOP').exists():
            raise InterruptedError('Author requested STOP.')

    def profile(self, values, jacobian=None):
        ix = self.indices
        return amplitude_profile(values[ix], self.data['observations_mm'], self.data['covariance_mm2'], self.cfg['reader_amplitude'], self.data['domain']['s_star_bounds'], None if jacobian is None else jacobian[ix])

    def event(self, data):
        row = dict(case=self.name, utc=utc(), elapsed_seconds=time.perf_counter() - self.started, **data)
        with (self.directory / 'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        return row

    def checkpoint_callback(self, phase, q, field, response=None, index=None):

        def callback(iterations, calls, seconds, loss):
            stop = (self.out / 'STOP').exists()
            if iterations == 1 or iterations % self.settings['logging_iterations'] == 0 or stop:
                progress = dict(case=self.name, phase=phase, direction=index, q=np.asarray(q).tolist(), iterations=iterations, calls=calls, phase_seconds=seconds, elapsed_seconds=time.perf_counter() - self.started, physical_objective=loss, utc=utc())
                atomic_json(self.out / 'progress.json', progress)
                print(progress, flush=True)
            if iterations % self.settings['checkpoint_iterations'] == 0 or stop:
                payload = dict(case=self.name, phase=phase, direction=index, q=np.asarray(q).tolist(), field=state_dict(field), anchor=copy.deepcopy(self.anchor), iterations=iterations, calls=calls, seconds=seconds)
                if response is not None:
                    payload['active_response'] = state_dict(response)
                save(self.out / 'active_training.pt', payload)
            if stop:
                raise KeyboardInterrupt('Author requested STOP.')
        return callback

    def _register_initial(self):
        q = np.asarray(self.anchor['q'])
        field = field_from(self.anchor['field'], self.cfg)
        values = reading(field, self.geometry, q, self.arrays, self.cfg)
        r, amplitude, _ = self.profile(values)
        self.entries[q.tobytes()] = dict(q=q, field=state_dict(field), values=values, residual=r, amplitude=amplitude, reused=True)

    def fun(self, q):
        self.stop_requested()
        key = q.tobytes()
        if key in self.entries:
            return self.entries[key]['residual']
        self.trials += 1
        self.current_phase = 'field'
        field = field_from(self.anchor['field'], self.cfg)
        interior, wall = (tensor(self.arrays['interior']), tensor(self.arrays['wall']))
        callback = self.checkpoint_callback('field', q, field)
        self.event(dict(event='trial_started', trial=self.trials, q=q.tolist()))
        result = optimize_parameters(field.parameters(), lambda: physical_loss(field, self.geometry, q, interior, wall, self.cfg), self.settings['field_optimizer'], callback)
        if result['interrupted'] or result['numerical_failure']:
            save(self.out / 'active_training.pt', dict(case=self.name, phase='field', q=q.tolist(), field=state_dict(field), anchor=copy.deepcopy(self.anchor), optimization=result))
            raise InterruptedError(f"Physical field stopped: {result['stop']}")
        values = reading(field, self.geometry, q, self.arrays, self.cfg)
        r, amplitude, _ = self.profile(values)
        self.entries[key] = dict(q=q.copy(), field=state_dict(field), values=values, residual=r, amplitude=amplitude, reused=False)
        self.event(dict(event='trial_evaluated', trial=self.trials, q=q.tolist(), amplitude=amplitude, readings_mm=values.tolist(), whitened_rmse=float(np.sqrt(np.mean(r * r))), optimization=result))
        return r

    def jac(self, q):
        self.stop_requested()
        entry = self.entries[q.tobytes()]
        if 'jacobian' in entry:
            return entry['jacobian']
        directory = self.directory / f'accepted_{len(self.accepted):04d}'
        directory.mkdir()
        available = time.perf_counter() - self.started
        accepted = dict(q=q.tolist(), field=entry['field'], responses=copy.deepcopy(self.anchor['responses']), response_anchor_q=list(self.anchor['response_anchor_q']))
        save(directory / 'state.pt', accepted)
        row = dict(directory=directory.relative_to(ROOT).as_posix(), q=q.tolist(), amplitude=entry['amplitude'], readings_mm=entry['values'].tolist(), whitened_rmse=float(np.sqrt(np.mean(entry['residual'] ** 2))), available_seconds=available)
        self.accepted.append(row)
        atomic_json(self.directory / 'trajectory.json', self.accepted)
        field = field_from(entry['field'], self.cfg)
        source = dict(network=self.cfg['base_network'], field=state_dict(field), delta=(q * np.array(self.cfg['coordinate_bounds'])).tolist())
        jacobian = []
        for index in range(7):
            self.stop_requested()
            cfg = dict(self.cfg, q=q.tolist(), direction=dict(index=index, name=NAMES[index]))
            response = LocalResponse(source, cfg)
            response.response.load_state_dict(accepted['responses'][index], strict=True)
            forcing = forcing_arrays(response, self.geometry, self.arrays, cfg)
            reused = np.array_equal(q, np.array(accepted['response_anchor_q']))
            if not reused:
                self.current_phase = f'response_{index}'
                result = optimize_parameters(response.response.parameters(), lambda: tangent_loss(response, self.geometry, tensor(self.arrays['interior']), tensor(self.arrays['wall']), forcing, cfg)['total'], self.settings['response_optimizer'], self.checkpoint_callback('response', q, field, response.response, index))
                accepted['responses'][index] = state_dict(response.response)
                save(directory / 'state.pt', accepted)
                self.event(dict(event='response_updated', accepted=len(self.accepted) - 1, direction=index, optimization=result))
                if result['interrupted'] or result['numerical_failure']:
                    raise InterruptedError(f"Response {index} stopped: {result['stop']}")
            response.assert_frozen()
            with torch.no_grad():
                jacobian.append(response_readings(response, self.geometry, self.arrays, forcing, cfg).numpy())
        jacobian = np.column_stack(jacobian)
        _, _, profiled = self.profile(entry['values'], jacobian)
        accepted['response_anchor_q'] = q.tolist()
        save(directory / 'state.pt', accepted)
        np.savez_compressed(directory / 'readings.npz', values_mm=entry['values'], jacobian_mm_per_q=jacobian)
        entry['jacobian'] = profiled
        self.anchor = accepted
        self.event(dict(event='anchor_ready', accepted=len(self.accepted) - 1, q=q.tolist(), whitened_rmse=row['whitened_rmse'], response_initialization_reused=entry['reused']))
        return profiled

    def run(self):
        result = bounded_least_squares(self.fun, self.jac, np.asarray(self.anchor['q'], dtype=float))
        entry = self.entries[result.x.tobytes()]
        final = dict(status='complete', case=self.name, stop=str(result.message), optimizer_success=bool(result.success), seconds=time.perf_counter() - self.started, residual_calls=int(result.nfev), jacobian_calls=int(result.njev), actual_field_solves=self.trials, q=result.x.tolist(), amplitude=entry['amplitude'], whitened_rmse=float(np.sqrt(np.mean(result.fun ** 2))), final_directory=self.accepted[-1]['directory'])
        write(self.directory / 'result.json', final)
        print(final, flush=True)
        return (copy.deepcopy(self.anchor), final)

def baseline_prediction(settings, out, cfg, data, geometry, baseline, result, readers):
    with np.load(ROOT / result['final_directory'] / 'readings.npz') as archive:
        y, j = (archive['values_mm'], archive['jacobian_mm_per_q'])
    beta = result['amplitude'] / cfg['reader_amplitude']
    zeta = torch.as_tensor(np.exp(1j * np.linspace(0, 2 * np.pi, 720, endpoint=False)))

    def boundary(q):
        z = GeometryAtQ(geometry, q).map_complex(zeta)
        return 1000 * torch.stack((z.real, z.imag), dim=1)
    bd = torch.autograd.functional.jacobian(boundary, tensor(baseline['q'])).numpy()
    gram, basis = boundary_metric(bd[:, 0, :] + 1j * bd[:, 1, :])
    layouts = {}
    null_projector = None
    for name, item in data.items():
        ix = [readers['indices'].index(i) for i in item['indices']]
        values = spectrum(beta * y[ix], beta * j[ix], np.array(item['covariance_mm2']), basis)
        layouts[name] = dict(singular_values_per_boundary_rms_mm=values['singular_values'].tolist(), directions_q_per_boundary_rms_mm=values['directions_q'].tolist())
        if name == 'baseline_4':
            null = values['directions_q'][:, 3:]
            null_projector = null @ null.T @ gram
    write(out / 'baseline_information.json', dict(q=baseline['q'], amplitude=result['amplitude'], boundary_gram_mm2=gram.tolist(), baseline_null_projector_q=null_projector.tolist(), layouts=layouts, timing='Calculated from the fitted baseline before either augmentation path or final truth evaluation.'))
