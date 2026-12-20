import numpy as np
import matplotlib.pyplot as plt

MAGGIE_TO_UJY = 3631e6


def plot_sed_breakdown(sed, samples=None, rest_frame=True, components=None,
                       component_colors=None, component_labels=None, plot_dustfree=None,
                       wave_range=None, ymin=None, ymax=None):

    # Redshift of the plot
    zred = sed['zred'] if rest_frame else 0
    frame = 'Rest' if rest_frame else 'Observed'
    if plot_dustfree is None:
        plot_dustfree = 'dustfree' in sed

    # Plot set-up (strip / SED / residuals); no residuals without observed photometry
    has_res = 'phot_obs' in sed and 'phot_model' in sed
    fig_h = 4.5 if has_res else 0.83*4.5           # without residuals the figure is 17% shorter
    off = 0 if has_res else 0.17
    rect = lambda bottom, height: [0, (bottom-off)*4.5/fig_h, 1, height*4.5/fig_h]
    fig = plt.figure(figsize=(7, fig_h))
    ax1 = fig.add_axes(rect(0.17, 0.70))
    ax2 = fig.add_axes(rect(0.87, 0.13), sharex=ax1)
    ax3 = fig.add_axes(rect(off, 0.17), sharex=ax1) if has_res else None

    # Wavelengths [um] and x range: the filters' span +- 3%
    wave = sed['wavelength'] / 1e4 / (1+zred)
    if wave_range is None:
        wave_min = min(f.wavelength[f.transmission > 0].min() for f in sed['filters']) / 1e4 / (1+zred)
        wave_max = max(f.wavelength[f.transmission > 0].max() for f in sed['filters']) / 1e4 / (1+zred)
        dx = wave_max - wave_min
        wave_range = (wave_min - 0.03*dx, wave_max + 0.03*dx)
    xmin, xmax = wave_range
    inside = (wave >= xmin) & (wave <= xmax)
    wavemask = np.convolve(inside, np.ones(3), mode='same') > 0   # one more sample each side

    # Median and 16-84% of each spectrum (single SED: no band)
    def spectrum(key, dustfree=False):
        get = (lambda s: s['dustfree'][key]) if dustfree else (lambda s: s[key])
        if not samples:
            return get(sed) * MAGGIE_TO_UJY, None, None
        lo, med, hi = np.percentile([get(s) for s in samples], [16, 50, 84], axis=0) * MAGGIE_TO_UJY
        return med, lo, hi

    def photometry(key):
        if not samples:
            return sed[key] * MAGGIE_TO_UJY, None, None
        lo, med, hi = np.percentile([s[key] for s in samples], [16, 50, 84], axis=0) * MAGGIE_TO_UJY
        return med, lo, hi

    ####################### Model spectra ######################################
    if components is None:
        components = sed['components']
    components = np.array(components)
    n = len(components)
    # Custom colours / labels: one per plotted component, or one per component of the SED
    def per_component(values):
        if values is None:
            return {}
        if len(values) == n:
            return dict(zip(components, values))
        if len(values) == len(sed['components']):
            return dict(zip(sed['components'], values))
        raise ValueError(f'{len(values)} values for {n} plotted components')
    custom_colors, custom_labels = per_component(component_colors), per_component(component_labels)

    ##### Sub-components, coloured by brightness rank (darkest = brightest)
    cmap = plt.get_cmap('gist_earth_r')
    spectra = {c: spectrum(c) for c in components}
    comp_order = np.argsort([np.median(spectra[c][0][inside]) for c in components])
    colors = {c: custom_colors.get(c, cmap((rank+1)/(n+2)))
              for rank, c in enumerate(components[comp_order])}
    labels = {c: custom_labels.get(c, sed['component_types'][c]) for c in components}

    ##### Total spectrum
    total, lo, hi = spectrum('total')
    if lo is not None:
        ax1.fill_between(wave[wavemask], lo[wavemask], hi[wavemask], color='k', alpha=0.2, lw=0)
    ax1.plot(wave[wavemask], total[wavemask], lw=1, color='k')
    for comp in components[comp_order]:
        c, lo, hi = spectra[comp]
        if lo is not None:
            ax1.fill_between(wave[wavemask], lo[wavemask], hi[wavemask], color=colors[comp], alpha=0.2, lw=0)
        ax1.plot(wave[wavemask], c[wavemask], lw=0.5, color=colors[comp])

    # Also plot unattenuated
    if plot_dustfree:
        for comp, color in [('total', 'k')] + [(c, colors[c]) for c in components[comp_order]]:
            ax1.plot(wave[wavemask], spectrum(comp, dustfree=True)[0][wavemask], lw=0.5,
                     color=color, dashes=[3, 6])

    # Labels (right of the axes), brightest first
    step = 1.36 * plt.rcParams['font.size'] / 72 / (0.70 * 4.5)     # in axes fraction
    y = 1 - 0.5*step
    ax1.text(1.01, y, 'Total' + (' (median)' if samples else ''), color='k',
             transform=ax1.transAxes, ha='left', va='center')
    for comp in components[comp_order][::-1]:
        y -= step
        ax1.text(1.01, y, labels[comp], color=colors[comp], transform=ax1.transAxes, ha='left', va='center')
    y -= 0.6*step
    # Attenuated or not; posterior band
    if plot_dustfree:
        for label, dashes in [('Dusty', []), ('Dust-free', [3, 6])]:
            y -= step
            ax1.plot([1.01, 1.04], [y, y], 'k', lw=0.5, dashes=dashes, transform=ax1.transAxes, clip_on=False)
            ax1.text(1.05, y, label, color='k', transform=ax1.transAxes, ha='left', va='center')
    if samples:
        y -= step
        ax1.plot([1.01, 1.04], [y, y], color='0.3', alpha=0.2, lw=6, solid_capstyle='butt',
                 transform=ax1.transAxes, clip_on=False)
        ax1.text(1.05, y, '16–84%', color='k', transform=ax1.transAxes, ha='left', va='center')

    ############################ Photometry ##############
    # Colors for different bands, by wavelength rank
    n_bands = len(sed['filters'])
    fwave = np.array([f.wave_effective for f in sed['filters']]) / 1e4 / (1+zred)
    rank = np.argsort(np.argsort(fwave))
    cmap = plt.get_cmap('jet')
    colors = np.array([cmap((r+2)/(n_bands+2)) for r in rank])
    # Desaturate really bright colors
    colors[np.sum(colors, axis=1) > 3.7, :3] -= 0.1
    colors[colors < 0] = 0

    # Photometry and error bars
    phot_keys = ['obs', 'model', 'intrinsic']
    markers = ['.', 's', 'D']
    sizes = [60, 50, 50]
    labels = ['Observed', 'Model', 'Model [intrinsic]']
    shown = [k for k in phot_keys if f'phot_{k}' in sed]
    for key, marker, ms in zip(phot_keys, markers, sizes):
        if key not in shown:
            continue
        if key == 'obs':
            phot, err = sed['phot_obs'] * MAGGIE_TO_UJY, sed['phot_unc'] * MAGGIE_TO_UJY
        else:
            phot, lo, hi = photometry(f'phot_{key}')
            err = None if lo is None else [np.maximum(phot-lo, 0), np.maximum(hi-phot, 0)]
        for i in range(n_bands):
            yerr = None if err is None else (err[i] if key == 'obs' else [[err[0][i]], [err[1][i]]])
            fc = colors[i] if key == 'obs' else 'none'
            ax1.errorbar(fwave[i], phot[i], ms=np.sqrt(ms), marker=marker, mec=colors[i], mfc=fc,
                         ecolor=colors[i], ls='none', yerr=yerr, capsize=3 if key == 'obs' else 0)

    # Photometry labels (top left)
    handles = [plt.Line2D([], [], marker=m, ms=np.sqrt(s), ls='none', mec='k',
                          mfc='k' if k == 'obs' else 'none', label=l)
               for k, m, s, l in zip(phot_keys, markers, sizes, labels) if k in shown]
    ax1.legend(handles=handles, loc='upper left', ncol=len(handles), frameon=False,
               handletextpad=0.1, columnspacing=1.2, borderaxespad=0.6)

    ###### Residuals ##############
    if has_res:
        model, lo, hi = photometry('phot_model')
        obs, unc = sed['phot_obs'] * MAGGIE_TO_UJY, sed['phot_unc'] * MAGGIE_TO_UJY
        chi = (obs - model) / unc
        ax3.axhspan(-3, 3, alpha=0.5, color='#f0f0f0', lw=0)
        ax3.axhspan(-1, 1, alpha=0.5, color='#e0e0e0', lw=0)
        ax3.axhline(0, lw=0.5, color='#aaa')
        reach = [np.abs(chi)]
        if lo is not None:     # the model's 16-84% range in the same units
            chi_lo, chi_hi = (obs - hi) / unc, (obs - lo) / unc
            reach += [np.abs(chi_lo), np.abs(chi_hi)]
            for i in range(n_bands):
                ax3.errorbar(fwave[i], chi[i], yerr=[[chi[i]-chi_lo[i]], [chi_hi[i]-chi[i]]],
                             fmt='none', ecolor=colors[i], elinewidth=1, capsize=0)
        for i in range(n_bands):
            ax3.scatter(fwave[i], chi[i], s=60, marker='.', color=colors[i], zorder=3)
        res_ylim = np.max(np.concatenate(reach)) * 1.3

    ##### Bands #####################
    for b, color, name in zip(sed['filters'], colors, sed['filter_names']):
        w = b.wavelength / 1e4 / (1+zred)
        t = b.transmission / np.max(b.transmission)
        ax2.fill_between(w, t, alpha=0.1, color=color, lw=0)
        ax2.plot(w, t, lw=0.5, color=color)
        half = w[t >= 0.5]
        ax2.text(0.5*(half.min()+half.max()), 0.5, name.replace('_', ' '), color=color, rotation=90,
                 ha='left', va='center', size=6, clip_on=True)

    # Set-up
    ax1.set_yscale('log')
    ax1.set_xlim(xmin, xmax)
    if ymin is not None or ymax is not None:
        ax1.set_ylim(bottom=ymin, top=ymax)
    ax2.set_ylim(0, 1.01)
    ax2.axis('off')

    # Axis labels
    ax1.set_ylabel(r'Flux [$\mu$Jy]')
    bottom = ax3 if has_res else ax1
    bottom.set_xlabel(fr'{frame}-frame wavelength [$\mu$m]')
    if has_res:
        ax1.spines['bottom'].set_visible(False)
        ax1.tick_params(which='both', bottom=False, labelbottom=False)
        ax3.spines['top'].set_linewidth(0.5)
        ax3.set_ylim(-res_ylim, res_ylim)
        ax3.set_ylabel(r'Residual [$\sigma$]')
        fig.align_ylabels([ax1, ax3])
    for ax in [ax1, ax3]:
        ax.yaxis.set_label_coords(-0.075, 0.5)

    return fig, (ax1, ax2, ax3)