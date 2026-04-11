"""
Plot predicted vs observed fluxes, summed over observations.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
import matplotlib.patches as mpatches


def plot_predicted_vs_observed(model, observations, theta, sps=None, output_file=None):
    """
    Create a comprehensive flux comparison plot across all observations.

    Shows:
    - Total flux (summed over all observations) as image comparison
    - Predicted and observed flux distributions
    - Residual map
    - Chi2 map
    """
    # Get predictions
    predictions = model.predict(theta, observations, sps=sps)

    # Sum fluxes across observations
    total_observed = np.zeros_like(observations[0].flux)
    total_predicted = np.zeros_like(observations[0].flux)
    total_var = np.zeros_like(observations[0].flux)
    mask = np.ones_like(observations[0].flux, dtype=bool)

    for i, obs in enumerate(observations):
        total_observed += obs.flux
        total_predicted += predictions[i]
        total_var += obs.uncertainty**2
        if obs.mask is not None:
            mask &= obs.mask

    total_uncertainty = np.sqrt(total_var)

    # Compute residuals and chi2
    residuals = total_predicted - total_observed
    chi2_map = (residuals / np.maximum(total_uncertainty, 1e-30))**2

    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # --- Row 1: Images ---
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(total_observed, origin='lower', cmap='viridis')
    ax1.set_title('Observed (summed)', fontsize=11, fontweight='bold')
    plt.colorbar(im1, ax=ax1, label='maggies')

    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(total_predicted, origin='lower', cmap='viridis')
    ax2.set_title('Predicted (summed)', fontsize=11, fontweight='bold')
    plt.colorbar(im2, ax=ax2, label='maggies')

    ax3 = fig.add_subplot(gs[0, 2])
    # Ratio: avoid division by zero
    ratio = np.where(total_observed > 0, total_predicted / total_observed, np.nan)
    im3 = ax3.imshow(ratio, origin='lower', cmap='RdBu_r', norm=LogNorm(vmin=0.1, vmax=10))
    ax3.set_title('Pred / Obs Ratio', fontsize=11, fontweight='bold')
    plt.colorbar(im3, ax=ax3, label='ratio')

    # --- Row 2: Residuals and Chi2 ---
    ax4 = fig.add_subplot(gs[1, 0])
    # Residuals in native units
    masked_residuals = np.where(mask, residuals, np.nan)
    vmax_res = np.nanpercentile(np.abs(masked_residuals), 95)
    im4 = ax4.imshow(masked_residuals, origin='lower', cmap='RdBu_r',
                     vmin=-vmax_res, vmax=vmax_res)
    ax4.set_title('Residuals (Pred - Obs)', fontsize=11, fontweight='bold')
    plt.colorbar(im4, ax=ax4, label='maggies')

    ax5 = fig.add_subplot(gs[1, 1])
    # Chi2 map (masked)
    masked_chi2 = np.where(mask, chi2_map, np.nan)
    im5 = ax5.imshow(masked_chi2, origin='lower', cmap='hot',
                     norm=LogNorm(vmin=np.nanpercentile(masked_chi2, 1),
                                  vmax=np.nanpercentile(masked_chi2, 99)))
    ax5.set_title('Chi2 per pixel', fontsize=11, fontweight='bold')
    plt.colorbar(im5, ax=ax5, label='chi2')

    ax6 = fig.add_subplot(gs[1, 2])
    # Normalized residuals (pull)
    normalized_residuals = residuals / np.maximum(total_uncertainty, 1e-30)
    masked_norm_res = np.where(mask, normalized_residuals, np.nan)
    vmax_norm = np.nanpercentile(np.abs(masked_norm_res), 95)
    im6 = ax6.imshow(masked_norm_res, origin='lower', cmap='RdBu_r',
                     vmin=-vmax_norm, vmax=vmax_norm)
    ax6.set_title('Pull (Residuals / Error)', fontsize=11, fontweight='bold')
    plt.colorbar(im6, ax=ax6, label='sigma')

    # --- Row 3: Distributions ---
    ax7 = fig.add_subplot(gs[2, 0])
    # Flux distributions
    obs_flat = total_observed[mask].flatten()
    pred_flat = total_predicted[mask].flatten()
    ax7.hist(obs_flat, bins=50, alpha=0.6, label='Observed', color='blue', edgecolor='k')
    ax7.hist(pred_flat, bins=50, alpha=0.6, label='Predicted', color='red', edgecolor='k')
    ax7.set_xlabel('Flux (maggies)', fontsize=10)
    ax7.set_ylabel('N pixels', fontsize=10)
    ax7.set_title('Flux Distribution', fontsize=11, fontweight='bold')
    ax7.legend()
    ax7.set_yscale('log')
    ax7.grid(True, alpha=0.3)

    ax8 = fig.add_subplot(gs[2, 1])
    # Residuals distribution
    res_flat = residuals[mask].flatten()
    ax8.hist(res_flat, bins=50, alpha=0.7, color='purple', edgecolor='k')
    ax8.axvline(0, color='k', linestyle='--', linewidth=2)
    ax8.set_xlabel('Residual (maggies)', fontsize=10)
    ax8.set_ylabel('N pixels', fontsize=10)
    ax8.set_title('Residual Distribution', fontsize=11, fontweight='bold')
    ax8.grid(True, alpha=0.3)

    ax9 = fig.add_subplot(gs[2, 2])
    # Chi2 per pixel distribution
    chi2_flat = chi2_map[mask].flatten()
    ax9.hist(chi2_flat, bins=50, alpha=0.7, color='orange', edgecolor='k')
    ax9.set_xlabel('Chi2', fontsize=10)
    ax9.set_ylabel('N pixels', fontsize=10)
    ax9.set_title('Chi2 Distribution', fontsize=11, fontweight='bold')
    ax9.set_yscale('log')
    ax9.axvline(1.0, color='g', linestyle='--', linewidth=2, label='Chi2=1')
    ax9.legend()
    ax9.grid(True, alpha=0.3)

    # Overall statistics
    total_chi2 = np.nansum(chi2_map[mask])
    n_pix = np.sum(mask)
    reduced_chi2 = total_chi2 / n_pix

    fig.suptitle(
        f'Predicted vs Observed Flux (summed over {len(observations)} obs)\n'
        f'Reduced Chi2: {reduced_chi2:.2f} | N pixels: {n_pix}',
        fontsize=13, fontweight='bold'
    )

    if output_file:
        plt.savefig(output_file, dpi=100, bbox_inches='tight')
        print(f"Saved to {output_file}")

    return fig, {
        'total_observed': total_observed,
        'total_predicted': total_predicted,
        'residuals': residuals,
        'chi2_map': chi2_map,
        'reduced_chi2': reduced_chi2,
        'total_chi2': total_chi2,
        'n_pixels': n_pix,
    }


def plot_flux_by_observation(model, observations, theta, sps=None, output_file=None):
    """
    Create comparison plots for each observation separately.
    """
    predictions = model.predict(theta, observations, sps=sps)
    n_obs = len(observations)

    ncols = min(3, n_obs)
    nrows = (n_obs + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 5*nrows))
    if n_obs == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, (obs, ax) in enumerate(zip(observations, axes)):
        pred = predictions[i]

        # Ratio map
        ratio = np.where(obs.flux > 0, pred / obs.flux, np.nan)
        im = ax.imshow(ratio, origin='lower', cmap='RdBu_r',
                       norm=LogNorm(vmin=0.1, vmax=10))

        filtname = obs.filtername if hasattr(obs, 'filtername') else f'obs {i}'
        ax.set_title(f'{filtname}\n(Pred/Obs ratio)', fontsize=11, fontweight='bold')
        plt.colorbar(im, ax=ax, label='ratio')

    # Hide unused subplots
    for ax in axes[n_obs:]:
        ax.set_visible(False)

    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=100, bbox_inches='tight')
        print(f"Saved to {output_file}")

    return fig


if __name__ == '__main__':
    # Example usage:
    # from your_model_module import model, observations, theta, sps
    #
    # fig, stats = plot_predicted_vs_observed(model, observations, theta, sps=sps,
    #                                          output_file='flux_comparison_summed.png')
    # print(f"Reduced chi2: {stats['reduced_chi2']:.2f}")
    #
    # fig2 = plot_flux_by_observation(model, observations, theta, sps=sps,
    #                                  output_file='flux_comparison_per_obs.png')
    pass
