import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import run_pinn_inverse_e2 as inverse
from run_pinn_response_f2 import read, write
from run_pinn_response_f2_execution import minimize_trajectory
from edzshape.forward import StaticForward
from edzshape.mapping import FrozenMap, omega
from edzshape.pinn import MixedField, TrainableMap, collocation, tensor
from edzshape.pinn_local_response import LocalResponse, forcing_arrays
from edzshape.pinn_m3 import covariance, operator_arrays, readings
from edzshape.pinn_profiled_inverse import amplitude_profile, optimize_parameters, physical_loss
from edzshape.pinn_response_field import tangent_loss
ROOT = Path(__file__).resolve().parents[1]

def configuration():
    settings = read(ROOT / 'inputs/settings.json')
    values = read(ROOT / 'inputs/geometry.json')
    values['c_base'] = np.array(values.pop('c_real')) + 1j * np.array(values.pop('c_imag'))
    for key in ('theta_points', 'chord_lengths'):
        values[key] = np.asarray(values[key])
    geometry = TrainableMap(FrozenMap(**values), bounds=settings['physics']['coordinate_bounds'])
    geometry.requires_grad_(False)
    return (settings, geometry)

def discretization(settings):
    arrays = {}
    for section, pkey, wkey in (('collocation', 'interior', 'wall'), ('evaluation_nodes', 'evaluation_interior', 'evaluation_wall')):
        cfg = settings[section]
        interior, wall = collocation(cfg['interior'], cfg['wall'], cfg['seed'], rho_min=settings['collocation']['rho_min'])
        arrays[pkey], arrays[wkey] = (interior.numpy(), wall.numpy())
    points, weights = operator_arrays(settings['pool'])
    indices = sorted({i for layout in settings['layouts'].values() for i in layout})
    arrays.update(points=points, weights=weights[indices], local_points=points)
    return (arrays, dict(indices=indices))

def synthetic_data(settings, geometry):
    cfg = settings['physics']
    targets = readings(StaticForward(geometry.fmap, **settings['synthetic_solver']), settings['pool'], np.asarray(settings['target_q']) * cfg['coordinate_bounds'], settings['target_amplitude'], cfg['K0'], cfg['nu'])
    cov = covariance(settings['pool'], settings)
    data = {}
    for name, indices in settings['layouts'].items():
        data[name] = dict(schema_version='m3_fixed_channels_v1', domain=dict(coordinate_bounds=cfg['coordinate_bounds'], s_star_bounds=settings['amplitude_bounds']), pool=settings['pool'], indices=indices, observations_mm=targets[indices].tolist(), covariance_mm2=cov[np.ix_(indices, indices)].tolist(), noise=dict(level=0))
    return (data, targets)

def output_directory(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT / 'results'):
        raise ValueError('Output directory must be inside results/.')
    path.mkdir(parents=True, exist_ok=False)
    return path

def prepare(out):
    settings, geometry = configuration()
    arrays, readers = discretization(settings)
    data, targets = synthetic_data(settings, geometry)
    out = output_directory(out)
    (out / 'inputs').mkdir()
    settings['inputs'] = {}
    for name, payload in data.items():
        destination = out / 'inputs' / f'{name}.json'
        write(destination, payload)
        settings['inputs'][name] = destination.relative_to(ROOT).as_posix()
    write(out / 'settings.json', settings)
    write(out / 'readers.json', readers)
    write(out / 'evaluation.json', dict(target_q=settings['target_q'], target_readings_mm=targets.tolist(), unused_indices=settings['unused_indices']))
    np.savez_compressed(out / 'collocation.npz', **arrays)
    cfg = settings['physics']
    torch.manual_seed(settings['field_seed'])
    field = MixedField(**cfg['base_network'])
    q = np.zeros(7)
    interior, wall = (tensor(arrays['interior']), tensor(arrays['wall']))

    def train(module, loss, options, destination):

        def callback(iterations, calls, seconds, value):
            if iterations == 1 or iterations % settings['logging_iterations'] == 0:
                print(dict(stage=destination.stem, iterations=iterations, calls=calls, seconds=seconds, loss=value), flush=True)
            if iterations % settings['checkpoint_iterations'] == 0:
                inverse.save(destination, inverse.state_dict(module))
        result = optimize_parameters(module.parameters(), loss, options, callback)
        inverse.save(destination, inverse.state_dict(module))
        write(destination.with_suffix('.json'), result)
        if result['interrupted'] or result['numerical_failure']:
            raise RuntimeError(result['stop'])
    train(field, lambda: physical_loss(field, geometry, q, interior, wall, cfg), settings['field_optimizer'], out / 'field.pt')
    checkpoint = dict(network=cfg['base_network'], field=inverse.state_dict(field), delta=q.tolist())
    responses = []
    for index in range(7):
        rcfg = dict(cfg, q=q.tolist(), direction=dict(index=index))
        response = LocalResponse(checkpoint, rcfg)
        forcing = forcing_arrays(response, geometry, arrays, rcfg)
        train(response.response, lambda: tangent_loss(response, geometry, interior, wall, forcing, rcfg)['total'], settings['response_optimizer'], out / f'response_{index}.pt')
        response.assert_frozen()
        responses.append(inverse.state_dict(response.response))
    inverse.save(out / 'initial_state.pt', dict(q=q.tolist(), field=checkpoint['field'], responses=responses, response_anchor_q=q.tolist()))
    print(f'Prepared field and seven shape responses: {out}', flush=True)

def load(prepared):
    prepared = (ROOT / prepared).resolve()
    settings = read(prepared / 'settings.json')
    _, geometry = configuration()
    with np.load(prepared / 'collocation.npz') as archive:
        arrays = dict(archive)
    readers = read(prepared / 'readers.json')
    state = torch.load(prepared / 'initial_state.pt', map_location='cpu', weights_only=True)
    evaluation = read(prepared / 'evaluation.json')
    return (settings, geometry, arrays, readers, state, evaluation)

def check():
    settings, geometry = configuration()
    cfg = settings['physics']
    torch.manual_seed(settings['field_seed'])
    field = MixedField(**cfg['base_network'])
    interior, wall = collocation(32, 16, settings['collocation']['seed'])
    loss = physical_loss(field, geometry, np.zeros(7), interior, wall, cfg)
    loss.backward()
    assert torch.isfinite(loss)
    assert all((p.grad is not None and torch.isfinite(p.grad).all() for p in field.parameters()))
    points, weights = operator_arrays(settings['pool'])
    arrays = dict(interior=interior.numpy(), wall=wall.numpy(), evaluation_interior=interior.numpy(), evaluation_wall=wall.numpy(), points=points, weights=weights, local_points=points)
    rcfg = dict(cfg, q=[0.0] * 7, direction=dict(index=0))
    response = LocalResponse(dict(network=cfg['base_network'], field=inverse.state_dict(field), delta=[0.0] * 7), rcfg)
    forcing = forcing_arrays(response, geometry, arrays, rcfg)
    value = tangent_loss(response, geometry, interior, wall, forcing, rcfg)['total']
    value.backward()
    assert torch.isfinite(value)
    assert all((p.grad is not None and torch.isfinite(p.grad).all() for p in response.response.parameters()))
    response.assert_frozen()
    data, _ = synthetic_data(settings, geometry)
    for payload in data.values():
        inverse.validate_data_only(payload)
    rng = np.random.default_rng(7)
    a, b, observed = (rng.normal(size=8), rng.normal(size=(8, 7)), rng.normal(size=8))
    bounds = [0.001, 100.0]
    _, _, derivative = amplitude_profile(a, observed, np.eye(8), 1.0, bounds, b)
    step = 1e-06
    for j in range(7):
        plus = amplitude_profile(a + step * b[:, j], observed, np.eye(8), 1.0, bounds)[0]
        minus = amplitude_profile(a - step * b[:, j], observed, np.eye(8), 1.0, bounds)[0]
        np.testing.assert_allclose(derivative[:, j], (plus - minus) / (2 * step), rtol=1e-06, atol=1e-08)
    vector, result = minimize_trajectory(lambda x: (float(x @ x), 2 * x), np.array([1.0, -2.0]), settings['field_optimizer'], lambda *args: None)
    assert result['optimizer_success'] and np.linalg.norm(vector) < 1e-08
    print('Checks passed: synthetic inputs, field/response gradients, amplitude profiling and optimizer.')

def evaluate(state, amplitude, cfg, geometry, data, target):
    angles = np.exp(2j * np.pi * np.arange(8192) / 8192)
    bounds = np.asarray(cfg['coordinate_bounds'])
    fmap = geometry.fmap
    delta, truth = (np.asarray(state['q']) * bounds, np.asarray(target['target_q']) * bounds)
    difference = omega(angles, fmap.R_of(delta), fmap.c_of(delta)) - omega(angles, fmap.R_of(truth), fmap.c_of(truth))
    points, weights = operator_arrays(data['pool'])
    field = inverse.field_from(state['field'], cfg)
    with torch.no_grad():
        predicted = inverse.fixed_readings(field, geometry, tensor(state['q']), points, tensor(weights), amplitude).numpy()
    indices = target['unused_indices']
    error = predicted[indices] - np.asarray(target['target_readings_mm'])[indices]
    return dict(boundary_rms_mm=float(1000 * np.sqrt(np.mean(abs(difference) ** 2))), unused_reading_rms_mm=float(np.sqrt(np.mean(error ** 2))))

def invert(out, prepared):
    settings, geometry, arrays, readers, initial, evaluation = load(prepared)
    out = output_directory(out)
    cfg = settings['physics']
    write(out / 'settings.json', settings)
    baseline = None
    data = {name: read(ROOT / path) for name, path in settings['inputs'].items()}
    for name in ('baseline_4', 'information_8', 'uniform_8'):
        path = inverse.InversePath(name, settings, initial if baseline is None else copy.deepcopy(baseline), out, arrays, geometry, cfg, readers)
        state, result = path.run()
        if baseline is None:
            baseline = copy.deepcopy(state)
            inverse.baseline_prediction(settings, out, cfg, data, geometry, baseline, result, readers)
        inverse.save(out / name / 'endpoint.pt', dict(state, amplitude=result['amplitude']))
        result.update(evaluate(state, result['amplitude'], cfg, geometry, path.data, evaluation))
        write(out / name / 'result.json', result)
        print(result, flush=True)

def main():
    parser = argparse.ArgumentParser(description='Train and run shape-response PINN cavity inversion.')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('check')
    preparation = commands.add_parser('prepare')
    preparation.add_argument('--out', default='results/preparation')
    solve = commands.add_parser('invert')
    solve.add_argument('--prepared', default='results/preparation')
    solve.add_argument('--out', default='results/noiseless')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=4):
        if args.command == 'check':
            check()
        elif args.command == 'prepare':
            prepare(args.out)
        else:
            invert(args.out, args.prepared)
if __name__ == '__main__':
    main()
