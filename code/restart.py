import numpy as np
from inverse import NAMES, field_from, save, state_dict
from edzshape.pinn import tensor
from edzshape.pinn_local_response import LocalResponse, forcing_arrays
from edzshape.pinn_profiled_inverse import optimize_parameters
from edzshape.pinn_response_field import tangent_loss

def finish_response_bank(path, first):
    q = np.asarray(path.anchor['q'])
    field = field_from(path.anchor['field'], path.cfg)
    source = dict(network=path.cfg['base_network'], field=state_dict(field), delta=(q * np.array(path.cfg['coordinate_bounds'])).tolist())
    for index in range(first, 7):
        path.stop_requested()
        cfg = dict(path.cfg, q=q.tolist(), direction=dict(index=index, name=NAMES[index]))
        response = LocalResponse(source, cfg)
        response.response.load_state_dict(path.anchor['responses'][index], strict=True)
        forcing = forcing_arrays(response, path.geometry, path.arrays, cfg)
        result = optimize_parameters(response.response.parameters(), lambda: tangent_loss(response, path.geometry, tensor(path.arrays['interior']), tensor(path.arrays['wall']), forcing, cfg)['total'], path.settings['response_optimizer'], path.checkpoint_callback('response', q, field, response.response, index))
        path.anchor['responses'][index] = state_dict(response.response)
        save(path.directory / 'recovered_anchor.pt', path.anchor)
        path.event(dict(event='response_updated', accepted=len(path.accepted) - 1, direction=index, resumed_anchor=True, optimization=result))
        if result['interrupted'] or result['numerical_failure']:
            raise InterruptedError(f"Recovered response {index} stopped: {result['stop']}")
    path.anchor['response_anchor_q'] = q.tolist()
    save(path.directory / 'recovered_anchor.pt', path.anchor)
