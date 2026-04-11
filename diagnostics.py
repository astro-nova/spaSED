"""
Diagnostic tools for understanding poor chi2 and flux predictions.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapz


def diagnose_flux_prediction(model, observations, theta, sps=None, return_components=False):
    """
    Detailed flux prediction inspection.

    Parameters
    ----------
    model : SceneModel or JaxSceneModel
    observations : list of ImageObservation
    theta : ndarray, shape (ndim,)
    sps : SpeculatorBasis or JaxSpeculatorBasis, optional
        Speculator basis. Required for JaxSceneModel.
    return_components : bool
        If True, return intermediate forward model components for debugging.

    Returns
    -------
    dict with keys:
        'observed_flux': [n_obs] array of observed total flux per observation
        'predicted_flux': [n_obs] array of predicted total flux per observation
        'observed_mag': [n_obs] array of observed total magnitude
        'predicted_mag': [n_obs] array of predicted total magnitude
        'flux_ratios': [n_obs] array of predicted/observed flux ratio
        'chi2_per_obs': [n_obs] array of chi2 per observation
        'components' (optional): dict with sed, filter_images, psf_convolved, resampled
    """

    # Forward model call
    output = model.predict(theta, observations, sps=sps, return_components=return_components)
    predictions = output[0] if return_components else output

    results = {}

    for i, obs in enumerate(observations):
        # Total flux (sum over all pixels)
        obs_flux = np.nansum(obs.flux)
        pred_flux = np.nansum(predictions[i])

        results[f'obs_{i}_observed_flux'] = obs_flux
        results[f'obs_{i}_predicted_flux'] = pred_flux
        results[f'obs_{i}_flux_ratio'] = pred_flux / obs_flux if obs_flux > 0 else np.inf

        # Convert to magnitudes (maggies to AB mags: m = -2.5 * log10(f))
        # Only if flux is positive
        if obs_flux > 0:
            obs_mag = -2.5 * np.log10(obs_flux)
            results[f'obs_{i}_observed_mag'] = obs_mag
        else:
            results[f'obs_{i}_observed_mag'] = np.nan

        if pred_flux > 0:
            pred_mag = -2.5 * np.log10(pred_flux)
            results[f'obs_{i}_predicted_mag'] = pred_mag
        else:
            results[f'obs_{i}_predicted_mag'] = np.nan

        # Chi2 (simple sum of squared residuals / error^2)
        residuals = (predictions[i] - obs.flux) / obs.uncertainty
        chi2 = np.nansum(residuals**2)
        results[f'obs_{i}_chi2'] = chi2
        results[f'obs_{i}_reduced_chi2'] = chi2 / np.sum(np.isfinite(residuals))

    if return_components:
        results['components'] = output[1]

    return results


def inspect_pixel_level_flux(model, observations, theta, sps=None, obs_idx=0, grid_size=(10, 10)):
    """
    Inspect flux predictions at individual pixels.

    Parameters
    ----------
    sps : SpeculatorBasis or JaxSpeculatorBasis, optional
        Speculator basis. Required for JaxSceneModel.
    obs_idx : int
        Which observation to inspect
    grid_size : tuple
        Shape (ny, nx) of pixels to sample

    Returns
    -------
    dict with 'observed', 'predicted', 'ratio', 'pixel_coords'
    """
    output = model.predict(theta, observations, sps=sps, return_components=True)
    predictions, components = output

    obs = observations[obs_idx]
    pred_image = predictions[obs_idx]

    ny, nx = obs.flux.shape
    # Sample evenly across the image
    sample_y = np.linspace(0, ny-1, grid_size[0], dtype=int)
    sample_x = np.linspace(0, nx-1, grid_size[1], dtype=int)

    results = {
        'observed': np.zeros(grid_size),
        'predicted': np.zeros(grid_size),
        'pixel_coords': [],
    }

    for i, y in enumerate(sample_y):
        for j, x in enumerate(sample_x):
            if obs.mask is not None and not obs.mask[y, x]:
                continue  # masked pixel
            results['observed'][i, j] = obs.flux[y, x]
            results['predicted'][i, j] = pred_image[y, x]
            results['pixel_coords'].append((y, x))

    results['ratio'] = results['predicted'] / np.maximum(results['observed'], 1e-20)

    return results


def check_model_sensitivity(model, observations, theta, sps=None, param_name='logmass', delta=0.01):
    """
    Check how sensitive the likelihood is to changes in a parameter.

    Parameters
    ----------
    sps : SpeculatorBasis or JaxSpeculatorBasis, optional
        Speculator basis. Required for JaxSceneModel.
    param_name : str
        Name of the parameter to perturb (e.g., 'logmass', 'dust2')
    delta : float
        Fractional perturbation (0.01 = 1%)

    Returns
    -------
    dict with 'nominal_chi2', 'perturbed_chi2', 'sensitivity'
    """
    # Get nominal prediction
    nominal = model.predict(theta, observations, sps=sps)
    nominal_chi2_total = 0

    for i, obs in enumerate(observations):
        residuals = (nominal[i] - obs.flux) / obs.uncertainty
        nominal_chi2_total += np.nansum(residuals**2)

    # Find which parameters correspond to param_name
    if hasattr(model, '_param_names'):
        param_indices = [
            j for j, name in enumerate(model._param_names)
            if param_name in name
        ]
    else:
        print(f"Model doesn't expose _param_names; can't identify {param_name}")
        return None

    if not param_indices:
        print(f"Parameter {param_name} not found in model")
        return None

    theta_pert = theta.copy()
    for idx in param_indices:
        if theta[idx] != 0:
            theta_pert[idx] *= (1 + delta)
        else:
            theta_pert[idx] += delta

    perturbed = model.predict(theta_pert, observations, sps=sps)
    perturbed_chi2_total = 0

    for i, obs in enumerate(observations):
        residuals = (perturbed[i] - obs.flux) / obs.uncertainty
        perturbed_chi2_total += np.nansum(residuals**2)

    sensitivity = (perturbed_chi2_total - nominal_chi2_total) / nominal_chi2_total

    return {
        'param': param_name,
        'nominal_chi2': nominal_chi2_total,
        'perturbed_chi2': perturbed_chi2_total,
        'delta': delta,
        'sensitivity': sensitivity,
    }


def plot_total_magnitude_comparison(model, observations, theta, sps=None, output_file=None):
    """
    Plot observed vs predicted total magnitude for each observation.

    Also shows pixel-by-pixel comparison if feasible.
    """
    diag = diagnose_flux_prediction(model, observations, theta, sps=sps)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Total magnitude comparison
    obs_indices = []
    obs_mags = []
    pred_mags = []

    for i in range(len(observations)):
        obs_mag = diag.get(f'obs_{i}_observed_mag')
        pred_mag = diag.get(f'obs_{i}_predicted_mag')

        if np.isfinite(obs_mag) and np.isfinite(pred_mag):
            obs_indices.append(i)
            obs_mags.append(obs_mag)
            pred_mags.append(pred_mag)

    axes[0].scatter(obs_mags, pred_mags, s=100, alpha=0.7, edgecolors='k')
    axes[0].set_xlabel('Observed magnitude (AB)', fontsize=11)
    axes[0].set_ylabel('Predicted magnitude (AB)', fontsize=11)
    axes[0].set_title('Total Magnitude Comparison')

    # Add 1:1 line
    lims = [
        np.min([axes[0].get_xlim(), axes[0].get_ylim()]),
        np.max([axes[0].get_xlim(), axes[0].get_ylim()]),
    ]
    axes[0].plot(lims, lims, 'k--', alpha=0.3, label='1:1')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Right: Flux ratio histogram
    flux_ratios = [
        diag.get(f'obs_{i}_flux_ratio') for i in range(len(observations))
    ]
    flux_ratios = [r for r in flux_ratios if np.isfinite(r)]

    axes[1].hist(flux_ratios, bins=20, edgecolor='k', alpha=0.7)
    axes[1].axvline(1.0, color='r', linestyle='--', label='ratio=1')
    axes[1].set_xlabel('Predicted / Observed Flux Ratio', fontsize=11)
    axes[1].set_ylabel('Count', fontsize=11)
    axes[1].set_title('Flux Ratio Distribution')
    axes[1].set_xscale('log')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=100, bbox_inches='tight')
        print(f"Saved to {output_file}")

    return fig, axes, diag


def print_flux_diagnostics(model, observations, theta, sps=None):
    """
    Pretty-print flux diagnostics.
    """
    diag = diagnose_flux_prediction(model, observations, theta, sps=sps)

    print("\n=== Flux Diagnostics ===")
    for i in range(len(observations)):
        print(f"\nObservation {i}:")
        obs_flux = diag.get(f'obs_{i}_observed_flux')
        pred_flux = diag.get(f'obs_{i}_predicted_flux')
        ratio = diag.get(f'obs_{i}_flux_ratio')

        print(f"  Observed total flux: {obs_flux:.3e} maggies")
        print(f"  Predicted total flux: {pred_flux:.3e} maggies")
        print(f"  Flux ratio (pred/obs): {ratio:.3e}")

        obs_mag = diag.get(f'obs_{i}_observed_mag')
        pred_mag = diag.get(f'obs_{i}_predicted_mag')
        if np.isfinite(obs_mag) and np.isfinite(pred_mag):
            print(f"  Observed magnitude: {obs_mag:.2f} AB mag")
            print(f"  Predicted magnitude: {pred_mag:.2f} AB mag")
            print(f"  Magnitude difference: {pred_mag - obs_mag:.3f} mag")

        chi2 = diag.get(f'obs_{i}_chi2')
        reduced = diag.get(f'obs_{i}_reduced_chi2')
        print(f"  Chi2: {chi2:.3e}")
        print(f"  Reduced chi2: {reduced:.3e}")


if __name__ == '__main__':
    # Example usage (you'll need to import your model, observations, and sps)
    # model = JaxSceneModel(...)
    # observations = [ImageObservation(...), ...]
    # sps = JaxSpeculatorBasis(...)
    # theta = initial_theta

    # print_flux_diagnostics(model, observations, theta, sps=sps)
    # fig, axes, diag = plot_total_magnitude_comparison(model, observations, theta, sps=sps, output_file='flux_comparison.png')
    # sens = check_model_sensitivity(model, observations, theta, sps=sps, param_name='logmass')
    # print(sens)
    pass
