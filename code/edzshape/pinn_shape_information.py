import numpy as np

def profile_matrix(base, jacobian, covariance):
    chol = np.linalg.cholesky(covariance)
    a, j = (np.linalg.solve(chol, base), np.linalg.solve(chol, jacobian))
    return (j - np.outer(a, a @ j) / (a @ a), -(a @ j) / (a @ a))

def spectrum(base, jacobian, covariance, basis=None):
    p, amplitude = profile_matrix(base, jacobian, covariance)
    basis = np.eye(7) if basis is None else basis
    _, singular, vt = np.linalg.svd(p @ basis, full_matrices=True)
    singular = np.pad(singular, (0, 7 - len(singular)))
    vectors = basis @ vt.T
    signs = np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(7)])
    vectors *= signs
    return dict(profiled_jacobian=p, singular_values=singular, directions_q=vectors, log_amplitude_per_q=amplitude)

def boundary_metric(boundary_jacobian_mm):
    b = boundary_jacobian_mm
    gram = (b.real.T @ b.real + b.imag.T @ b.imag) / len(b)
    chol = np.linalg.cholesky(gram)
    return (gram, np.linalg.solve(chol.T, np.eye(7)))

def mode_records(directions, base, jacobian, covariance, boundary_jacobian_mm, anchor):
    p, amplitude = profile_matrix(base, jacobian, covariance)
    result = []
    for v in directions.T:
        b = boundary_jacobian_mm @ v
        rms = np.sqrt(np.mean(abs(b) ** 2))
        vmm = v / rms
        response = jacobian @ vmm
        alpha = float(amplitude @ vmm)
        q = np.asarray(anchor)

        def reach(direction):
            nz = direction != 0
            distances = np.where(direction[nz] > 0, 1 - q[nz], -1 - q[nz]) / direction[nz]
            return float(np.min(distances))
        result.append(dict(direction_q=v.tolist(), q_per_boundary_rms_mm=vmm.tolist(), boundary_rms_mm_per_direction=float(rms), boundary_max_mm_per_rms_mm=float(abs(b).max() / rms), raw_readings_mm_per_boundary_rms_mm=response.tolist(), profiled_readings_mm_per_boundary_rms_mm=(response + alpha * base).tolist(), profiled_whitened_norm_per_boundary_rms_mm=float(np.linalg.norm(p @ vmm)), log_amplitude_per_boundary_rms_mm=alpha, shape_box_positive_rms_mm=reach(vmm), shape_box_negative_rms_mm=reach(-vmm)))
    return result
